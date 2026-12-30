import copy
import hashlib
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Literal, cast

import numpy as np
import torch

from bitdraft.config import (
    BinaryCalibration,
    BinaryMode,
    Features,
    Grouping,
    Optimization,
    Sample,
    Schedule,
    TrainConfig,
    default_step_sizes,
)
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    canonical_json,
    file_ref,
    integer,
    read_json,
    record,
    resolve_ref,
    sequence,
    write_json,
)
from bitdraft.model.calibration import TRUST_MULTIPLE, calibrate, choose_bound, fit_rows
from bitdraft.model.w1m import Layer, Projection, bound_latents, clamp_latents, feature_parameters
from bitdraft.model.weights import load_fc, load_w1m
from bitdraft.train.dataset import Capture, CaptureCache, TrainingCorpus, Window
from bitdraft.train.diagnostics import evaluate_dev, replay_agreement
from bitdraft.train.fusing import fuse_corpus
from bitdraft.train.trainer import Trainer, run_training
from tests.numerical.fixtures import TinyInputs, make_tiny_inputs, tiny_geometry


def _cfg(
    out: Path,
    inputs: TinyInputs,
    *,
    slots: int = 4,
    schedule: Schedule | None = None,
    features: Features | None = None,
    telemetry: bool = False,
) -> TrainConfig:
    return TrainConfig(
        source=inputs.source,
        baseline=inputs.baseline,
        vocabulary=inputs.vocabulary,
        corpus=inputs.corpus,
        output=out,
        device="cpu",
        seed=8101,
        updates=6,
        slots=slots,
        grouping=Grouping(max_windows=8, activation_bytes=1024**3, device_bytes=2 * 1024**3),
        optimization=Optimization(
            step_sizes=default_step_sizes(),
            schedule=Schedule(decay="constant") if schedule is None else schedule,
            latent_multiple=3.0,
        ),
        features=Features() if features is None else features,
        telemetry=telemetry,
    )


class TestCalibrationAndFeatures(unittest.TestCase):
    def test_calibrate_clip_grid_wls_trust_clamp_and_determinism(self) -> None:
        gen = torch.Generator().manual_seed(5)
        w = torch.randn((8, 16), generator=gen) * 0.2
        proj = Projection(
            w, 4, torch.nn.Parameter(torch.zeros(16)), torch.nn.Parameter(torch.tensor(0.0))
        )
        massive = [torch.randn((6, 16), generator=gen) * 40.0]
        bound = choose_bound(proj, massive, w)
        self.assertGreater(bound, 5.0)
        with torch.no_grad():
            proj.log_clip.fill_(float(torch.tensor(bound).log().item()))
        self.assertLess(
            float(str(fit_rows(proj, massive, w, fit_midpoint=True)["relative_residual"])), 0.7
        )

        clamp_proj = Projection(
            torch.ones((4, 8)) * 0.01,
            4,
            torch.nn.Parameter(torch.zeros(8)),
            torch.nn.Parameter(torch.tensor(0.0)),
        )
        init_scale = clamp_proj.scale.detach().clone()
        clamped = fit_rows(
            clamp_proj,
            [torch.randn((16, 8), generator=gen) * 0.5],
            torch.ones((4, 8)) * (TRUST_MULTIPLE * 10.0),
            fit_midpoint=False,
        )
        self.assertEqual(clamped["kept_initial_scale_rows"], 4)
        self.assertTrue(torch.equal(clamp_proj.scale.detach(), init_scale))

        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=2)
            with TrainingCorpus(inputs.corpus, seed=8101, shape=geom, slots=4) as corpus:
                m_a = load_w1m(
                    inputs.source,
                    inputs.baseline,
                    inputs.vocabulary,
                    geometry=geom,
                    latent_multiple=None,
                )
                m_b = copy.deepcopy(m_a)
                m_c = copy.deepcopy(m_a)
                sample = Sample(2, 2, 7)
                reference = calibrate(m_a, corpus, sample=sample, slots=4)
                self.assertEqual(reference, calibrate(m_b, corpus, sample=sample, slots=4))
                accelerated = calibrate(m_c, corpus, sample=sample, slots=4, device_search=True)
                self.assertEqual(reference.pop("bound_search"), "reference")
                self.assertEqual(accelerated.pop("bound_search"), "device")
                self.assertEqual(accelerated, reference)
                with torch.no_grad():
                    m_c.named_projections()[0][1].log_gain.fill_(float("nan"))
                with self.assertRaisesRegex(ValueError, "finite"):
                    calibrate(m_c, corpus, sample=sample, slots=4, device_search=True)

    def test_feature_switches_exclude_and_fix_params(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=1)
            for name, feat in (
                ("scale", Features(scale="fixed")),
                ("midpoint", Features(midpoint="off")),
            ):
                model = load_w1m(
                    inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom, features=feat
                )
                self.assertNotIn(name, model.parameter_groups())
                before = [p.detach().clone() for p in feature_parameters(model, name)]
                with TrainingCorpus(inputs.corpus, seed=8101, shape=geom, slots=4) as corpus:
                    Trainer(model, corpus, _cfg(Path(tmp) / name, inputs, features=feat)).step()
                for b, a in zip(before, feature_parameters(model, name), strict=True):
                    self.assertTrue(torch.equal(b, a.detach()))

    def test_bound_and_clamp_latents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=1)
            model = load_w1m(
                inputs.source,
                inputs.baseline,
                inputs.vocabulary,
                geometry=geom,
                latent_multiple=None,
            )
            gen = torch.Generator().manual_seed(17)
            feats = torch.randn((8, geom.taps * geom.hidden), generator=gen) * 0.2
            before = (
                model.forward(feats, (1, 2, 3, 4, 5, 6, 7, 8), anchor=2, slots=4).detach().clone()
            )
            bound_latents(model, 3.0)
            self.assertTrue(
                torch.equal(
                    before,
                    model.forward(feats, (1, 2, 3, 4, 5, 6, 7, 8), anchor=2, slots=4).detach(),
                )
            )
            with torch.no_grad():
                for _, proj in model.named_projections():
                    proj.latent_sign.mul_(4.0)
            clamp_latents(model)
            for _, proj in model.named_projections():
                self.assertLessEqual(float(proj.latent_sign.detach().abs().max().item()), 1.0)


class TestTrainerAndPrefetch(unittest.TestCase):
    def test_guarded_training_from_file_and_control_recipe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=1)
            spec: Record = {
                "source": str(inputs.source),
                "baseline": str(inputs.baseline),
                "vocabulary": str(inputs.vocabulary),
                "corpus": str(inputs.corpus),
                "geometry": geom.to_dict(),
                "updates": 2,
                "device": "cpu",
            }

            def parse(**options: object) -> TrainConfig:
                return TrainConfig.from_file(write_json(Path(tmp) / "cfg.json", spec | options))

            default = parse()
            self.assertEqual(default.binary_update, "reference")
            self.assertEqual(default.recipe_hash(), parse(binary_update="reference").recipe_hash())
            guarded = parse(binary_update="guarded")
            self.assertNotEqual(default.recipe_hash(), guarded.recipe_hash())
            self.assertNotEqual(
                guarded.recipe_hash(), parse(binary_update="recompute").recipe_hash()
            )
            with self.assertRaisesRegex(ValueError, "binary_update"):
                parse(binary_update="invalid")
            with self.assertRaisesRegex(ValueError, "bounded binary"):
                parse(binary_update="guarded", plain=True, table_quantizer=str(inputs.quantizer))
            summary = run_training(guarded)
            self.assertEqual(summary["binary_update"], "guarded")
            self.assertEqual(record(summary["binary_counts"])["adam"], 2)
            saved = read_json(guarded.output / "result.json")
            saved["checkpoint"] = str(resolve_ref(saved["checkpoint"], guarded.output))
            export = record(saved["export"])
            export["path"] = str(resolve_ref(export, guarded.output, verify=True))
            self.assertEqual(summary, saved)

    def assert_training_equal(self, expected: Trainer, actual: Trainer) -> None:
        self.assertEqual(expected.last_loss, actual.last_loss)
        self.assertEqual(expected.last_gradient_norm, actual.last_gradient_norm)
        self.assertEqual((expected.cursor, expected.updates), (actual.cursor, actual.updates))
        for left, right in zip(expected.model.parameters(), actual.model.parameters(), strict=True):
            self.assertTrue(torch.equal(left, right))
            assert left.grad is not None and right.grad is not None
            self.assertTrue(torch.equal(left.grad, right.grad))
            for name in ("step", "exp_avg", "exp_avg_sq"):
                self.assertTrue(
                    torch.equal(
                        expected.optimizer.state[left][name], actual.optimizer.state[right][name]
                    )
                )

    def test_guarded_updates_match_split_reference_and_exact_resume(self) -> None:
        class ScreenTrainer(Trainer):
            calls = 0

            def group_loss(
                self,
                capture: Capture,
                windows: tuple[Window, ...],
                slots: int,
                total_windows: int | None = None,
            ) -> torch.Tensor:
                self.calls += 1
                return super().group_loss(capture, windows, slots, total_windows)

        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=2)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=2)
            cfg = _cfg(Path(tmp), inputs, telemetry=True)
            model = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)
            with TrainingCorpus(inputs.corpus, seed=8101, shape=geom, slots=4) as corpus:
                cap, windows, _ = corpus.sample(0)
                reference = ScreenTrainer(copy.deepcopy(model), corpus, cfg)
                reference.update(cap, windows[:3], slots=4, piece_limit=1)
                self.assertEqual(reference.calls, 3)
                modes: tuple[BinaryMode, ...] = ("guarded", "recompute")
                for mode in modes:
                    with self.subTest(mode=mode):
                        fast = replace(cfg, binary_update=mode)
                        trainer = ScreenTrainer(copy.deepcopy(model), corpus, fast)
                        trainer.update(cap, windows[:3], slots=4, piece_limit=1)
                        self.assertEqual(trainer.calls, 3)
                        self.assert_training_equal(reference, trainer)
                        counts = trainer.binary_counts
                        self.assertEqual(counts["sign"], 18)
                        self.assertEqual(counts["checks"], 48)
                        self.assertEqual(counts["cache"], 24)
                        self.assertEqual(counts["clamps"], 1)
                        self.assertEqual(counts["adam"], 1)
                        self.assertEqual(counts["tf32_calls"], 0)
                        self.assertEqual(counts["recomputed"], 18 if mode == "recompute" else 0)
                        self.assertEqual(counts["packs"], counts["recomputed"])
                        ckpt = trainer.save_checkpoint()
                        with self.assertRaisesRegex(ValueError, "recipe mismatch"):
                            reference.restore(ckpt)
                        trainer.step()
                        resumed = Trainer(copy.deepcopy(model), corpus, fast)
                        resumed.restore(ckpt)
                        resumed.step()
                        self.assert_training_equal(trainer, resumed)
                self.assertFalse(any(reference.binary_counts.values()))

    def test_guarded_updates_reject_unsafe_inputs_before_adam(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=1)
            cfg = replace(_cfg(Path(tmp), inputs), binary_update="recompute")
            with self.assertRaisesRegex(ValueError, "bounded binary"):
                replace(cfg, optimization=Optimization(latent_multiple=None))
            model = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)
            projection = model.named_projections()[0][1]
            with TrainingCorpus(inputs.corpus, seed=8101, shape=geom, slots=4) as corpus:
                trainer = Trainer(model, corpus, cfg)
                with torch.autocast("cpu"), self.assertRaisesRegex(ValueError, "F32 arithmetic"):
                    trainer.step()
                with torch.no_grad():
                    projection.log_gain.fill_(1000.0)
                with self.assertRaisesRegex(ValueError, "nonfinite cache, quantizer input"):
                    trainer.step()
                cap, windows, _ = corpus.sample(0)
                with self.assertRaisesRegex(ValueError, "nonfinite quantizer input"):
                    trainer.group_loss(cap, windows[:1], slots=4)
                self.assertFalse(trainer.optimizer.state)
                self.assertEqual((trainer.cursor, trainer.updates), (0, 0))
                with torch.no_grad():
                    projection.log_gain.zero_()
                trainer.step()
                self.assertEqual(trainer.binary_counts["adam"], 1)
                ckpt = trainer.save_checkpoint()
                state = torch.load(ckpt, weights_only=True)
                state["model"]["blocks.0.gate.latent_sign"][0, 0] = 2
                torch.save(state, ckpt)
                version = projection.latent_sign._version
                with self.assertRaisesRegex(ValueError, "checkpoint sign master"):
                    trainer.restore(ckpt)
                self.assertEqual(projection.latent_sign._version, version)

                def mutate_before_recompute(grad: torch.Tensor) -> None:
                    with torch.no_grad():
                        projection.latent_sign[0, 0] = 2

                with (
                    model.output_norm.register_hook(mutate_before_recompute),
                    self.assertRaisesRegex(ValueError, "rematerialized operand changed"),
                ):
                    trainer.step()
                with self.assertRaisesRegex(ValueError, "changed outside update"):
                    trainer.step()
                with self.assertRaisesRegex(ValueError, "outside .*1,1"):
                    Trainer(model, corpus, cfg)
                self.assertEqual(trainer.binary_counts["adam"], 1)

    def test_trainer_piece_accumulation_cosine_and_nonfinite_abort(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=1)
            sched = Schedule(decay="cosine", warmup_updates=2, start_update=0, final_update=6)
            with TrainingCorpus(inputs.corpus, seed=8101, shape=geom, slots=4) as corpus:
                m1 = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)
                m2, m3 = copy.deepcopy(m1), copy.deepcopy(m1)
                t1 = Trainer(m1, corpus, _cfg(Path(tmp) / "a", inputs, schedule=sched))
                t2 = Trainer(m2, corpus, _cfg(Path(tmp) / "b", inputs, schedule=sched))
                t3 = Trainer(
                    m3, corpus, _cfg(Path(tmp) / "c", inputs, schedule=sched, telemetry=True)
                )
                cap, windows, _ = corpus.sample(0)
                loss1 = t1.update(cap, windows[:3], slots=4, piece_limit=None)
                loss2 = t2.update(cap, windows[:3], slots=4, piece_limit=1)
                loss3 = t3.update(cap, windows[:3], slots=4, piece_limit=None)
                self.assertAlmostEqual(loss1, loss2, places=4)
                self.assertEqual(loss1, loss3)
                self.assertEqual((t2.pieces, t2.split_steps), (3, 1))
                for p1, p2, p3 in zip(
                    m1.parameters(), m2.parameters(), m3.parameters(), strict=True
                ):
                    self.assertTrue(torch.allclose(p1.detach(), p2.detach(), atol=1e-5))
                    self.assertTrue(torch.equal(p1.detach(), p3.detach()))
                assert (
                    t3.telemetry is not None
                    and t3.telemetry.snapshot(t3.updates, t3.clocks) is not None
                )

                before = [p.detach().clone() for p in m1.parameters()]
                bad_feats = cap.features.clone()
                bad_feats[0, 0] = float("nan")
                with self.assertRaises((ValueError, RuntimeError)):
                    t1.update(
                        type(cap)(cap.record_id, cap.tokens, bad_feats, cap.windows, cap.fused),
                        windows[:3],
                        slots=4,
                    )
                for prev, cur in zip(before, m1.parameters(), strict=True):
                    self.assertTrue(torch.equal(prev, cur.detach()))

    def test_resume_rejects_changed_capture_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(root, geometry=geom, records=1)
            cfg = replace(
                _cfg(root / "base", inputs),
                updates=1,
                geometry=geom.to_dict(),
                binary_update="recompute",
            )
            first = run_training(cfg)
            resume = replace(
                cfg,
                output=root / "resume",
                mode="resume",
                parent=Path(str(first["checkpoint"])),
                updates=2,
            )
            row = record(sequence(read_json(inputs.corpus)["records"])[0])
            metadata = Path(str(record(row["metadata"])["path"]))
            original = metadata.read_bytes()
            metadata.write_bytes(original[:-1] + b" ")
            with self.assertRaisesRegex(ValueError, "sha256 mismatch"):
                run_training(resume)
            metadata.write_bytes(original)
            feature = Path(str(record(sequence(row["files"])[0])["path"]))
            data = bytearray(feature.read_bytes())
            data[0] ^= 1
            feature.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "feature file sha256 mismatch"):
                run_training(resume)
            self.assertFalse((resume.output / "result.json").exists())
            data[0] ^= 1
            feature.write_bytes(data)
            resumed = run_training(resume)
            whole = run_training(replace(cfg, output=root / "whole", updates=2))
            self.assertEqual(resumed["last_loss"], whole["last_loss"])
            self.assertEqual(record(resumed["export"])["sha256"], record(whole["export"])["sha256"])
            self.assertEqual(record(resumed["binary_counts"])["adam"], 1)

    def test_resume_and_continue_reject_damaged_state_before_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(root, geometry=geom, records=1)
            cfg = replace(_cfg(root, inputs), binary_update="recompute")
            model = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)
            with TrainingCorpus(inputs.corpus, shape=geom) as corpus:
                source = Trainer(copy.deepcopy(model), corpus, cfg)
                source.step()
                checkpoint = source.save_checkpoint()
                trainer = Trainer(model, corpus, cfg)
                version = model.output_norm._version
                for fault in (
                    "missing",
                    "order",
                    "step",
                    "nan",
                    "variance",
                    "cursor",
                    "rng",
                    "alias",
                ):
                    with self.subTest(fault=fault):
                        state = torch.load(checkpoint, weights_only=True)
                        optimizer = state["optimizer"]
                        moments = optimizer["state"]
                        if fault == "missing":
                            del moments[0]
                        elif fault == "order":
                            optimizer["param_groups"][0]["params"].reverse()
                        elif fault == "step":
                            moments[0]["step"].add_(1)
                        elif fault == "nan":
                            moments[0]["exp_avg"].fill_(float("nan"))
                        elif fault == "variance":
                            moments[0]["exp_avg_sq"].fill_(-1)
                        elif fault == "cursor":
                            state["cursor"] = 0
                        elif fault == "rng":
                            state["rng"] = state["rng"][:-1]
                        else:
                            name = "blocks.0.up.log_gain"
                            state["model"][name] = state["model"][name] + 1
                        damaged = root / "damaged.pt"
                        torch.save(state, damaged)
                        for mode in ("resume", "continue"):
                            with (
                                self.subTest(mode=mode),
                                self.assertRaisesRegex(ValueError, "checkpoint"),
                            ):
                                trainer.restore(damaged, mode=mode)
                            self.assertEqual(model.output_norm._version, version)
                            self.assertFalse(trainer.optimizer.state)
                            self.assertEqual(trainer.updates, 0)
                trainer.restore(checkpoint)
                self.assertEqual(trainer.last_loss, source.last_loss)

    def test_checkpoint_resume_continue_and_branch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=2)
            cfg = _cfg(Path(tmp) / "base", inputs)
            with TrainingCorpus(inputs.corpus, seed=8101, shape=geom, slots=4) as corpus:
                torch.manual_seed(101)
                m_ref = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)
                t_ref = Trainer(m_ref, corpus, cfg)
                t_ref.step()
                ckpt = t_ref.save_checkpoint()
                loss2 = t_ref.step()

                m_res = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)
                t_res = Trainer(m_res, corpus, cfg)
                t_res.restore(ckpt, mode="resume")
                self.assertEqual(t_res.step(), loss2)
                for pr, ps in zip(m_ref.parameters(), m_res.parameters(), strict=True):
                    self.assertTrue(torch.equal(pr.detach(), ps.detach()))

                original = read_json(inputs.corpus)
                original["records"] = list(reversed(sequence(original["records"])))
                changed = inputs.corpus.with_name("reordered.json")
                atomic_write_bytes(changed, canonical_json(original))
                with TrainingCorpus(changed, seed=8101, shape=geom, slots=4) as reordered:
                    rejected = Trainer(m_res, reordered, cfg)
                    with self.assertRaisesRegex(ValueError, "resume dataset mismatch"):
                        rejected.restore(ckpt)
                    self.assertEqual(rejected.cursor, 0)
                    self.assertFalse(rejected.optimizer.state)
                with TrainingCorpus(inputs.corpus, seed=8102, shape=geom, slots=4) as shuffled:
                    with self.assertRaisesRegex(ValueError, "resume input mismatch"):
                        Trainer(m_res, shuffled, cfg).restore(ckpt)

                t_cont = Trainer(
                    load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom),
                    corpus,
                    cfg,
                )
                t_cont.restore(ckpt, mode="continue")
                self.assertEqual((t_cont.updates, t_cont.cursor), (1, 0))
                self.assertTrue(bool(t_cont.optimizer.state))
                t_cont.step()
                advanced = t_cont.save_checkpoint()
                stale = Trainer(copy.deepcopy(m_ref), corpus, replace(cfg, updates=1))
                stale.restore(advanced, mode="continue")
                with self.assertRaisesRegex(ValueError, "exceeds requested update budget"):
                    stale.train()

                t_br = Trainer(
                    load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom),
                    corpus,
                    cfg,
                )
                t_br.restore(ckpt, mode="branch")
                self.assertEqual((t_br.updates, t_br.cursor), (0, 0))
                self.assertFalse(bool(t_br.optimizer.state))

    def test_capture_cache_prefetch_and_fuse_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=2)
            with (
                TrainingCorpus(inputs.corpus, seed=8101, shape=geom, slots=4) as corpus,
                CaptureCache(hidden=geom.hidden, max_entries=1, verify=True) as cache,
            ):
                row0 = corpus.rows[0]
                sync0 = cache.load(row0.entry, row0.root)
                damaged = copy.deepcopy(row0.entry)
                record(sequence(damaged["files"])[0])["sha256"] = "0" * 64
                cache.prefetch(row0.cache_key, damaged, row0.root)
                with self.assertRaisesRegex(ValueError, "feature file sha256 mismatch"):
                    cache.get(row0.cache_key, row0.entry, row0.root)
                cache.prefetch(row0.cache_key, row0.entry, row0.root)
                self.assertTrue(
                    torch.equal(
                        sync0.features, cache.get(row0.cache_key, row0.entry, row0.root).features
                    )
                )

            res = fuse_corpus(
                inputs.corpus,
                inputs.baseline,
                Path(tmp) / "fused",
                dtype="f16",
                rows=8,
                device="cpu",
                geometry=geom,
            )
            fused_manifest = Path(str(record(res["corpus"])["path"]))
            fc, _ = load_fc(inputs.baseline, geometry=geom)
            with (
                TrainingCorpus(inputs.corpus, seed=8101, shape=geom, slots=4) as raw_c,
                TrainingCorpus(fused_manifest, seed=8101, shape=geom, slots=4) as fused_c,
            ):
                expected = torch.nn.functional.linear(raw_c.load(0).features.float(), fc).half()
                self.assertTrue(
                    torch.allclose(fused_c.load(0).features.float(), expected.float(), atol=1e-3)
                )

    def test_fusion_preserves_mixture_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(root, geometry=geom, records=1)
            raw = read_json(inputs.corpus)
            dev = record(sequence(read_json(inputs.dev_corpus)["records"])[0])
            dev_meta = Path(str(record(dev["metadata"])["path"]))
            dev["metadata"] = file_ref(dev_meta, root)
            joined = write_json(
                root / "joined.json", raw | {"records": [*sequence(raw["records"]), dev]}
            )
            mixture = write_json(
                root / "mix.json",
                {
                    "schema": "corpus-mixture-v1",
                    "target_sha256": raw["target_sha256"],
                    "components": [{"kind": "corpus-v1", "source": file_ref(joined)}],
                    "protected": ["train-0"],
                },
            )
            result = fuse_corpus(
                mixture, inputs.baseline, root / "fused", device="cpu", geometry=geom
            )
            manifest = Path(str(record(result["corpus"])["path"]))
            with self.assertRaisesRegex(ValueError, "protected identity"):
                TrainingCorpus(manifest, shape=geom, verify=True)

    def test_evaluate_dev_and_replay_agreement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=1)
            model = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)
            rng_before = torch.get_rng_state()
            dev_res = evaluate_dev(model, inputs.dev_corpus, slots=4, device="cpu")
            self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
            self.assertGreater(int(str(dev_res["windows"])), 0)
            dev_raw = read_json(inputs.dev_corpus)
            tainted_dev = write_json(
                Path(tmp) / "tainted-dev.json",
                dict(dev_raw)
                | {
                    "records": [
                        dict(record(sequence(dev_raw["records"])[0]))
                        | {"aliases": ["prefix-HeldOut24-alias"]}
                    ]
                },
            )
            with self.assertRaisesRegex(ValueError, "protected"):
                evaluate_dev(model, tainted_dev, slots=4, device="cpu")

            ref_manifest = read_json(inputs.corpus)
            ref_row = record(sequence(ref_manifest["records"])[0])
            ref_meta_path = Path(str(record(ref_row["metadata"])["path"]))
            ref_meta = read_json(ref_meta_path)
            t_digest = hashlib.sha256(
                canonical_json({"tokens": ref_meta["input_tokens"]})[:-1]
            ).hexdigest()

            def make_replay(name: str, drift: float, alter_token: bool) -> Path:
                cell = Path(tmp) / name / "train-0"
                cell.mkdir(parents=True)
                files: list[Record] = []
                for item in sequence(ref_row["files"]):
                    src = Path(str(record(item)["path"]))
                    dst = cell / src.name
                    if drift and src.name == "layer-2.f32":
                        arr = np.frombuffer(src.read_bytes(), dtype=np.float32).copy()
                        arr[0] += np.float32(drift)
                        atomic_write_bytes(dst, arr.tobytes())
                    else:
                        atomic_write_bytes(dst, src.read_bytes())
                    files.append(file_ref(dst))
                toks = list(sequence(ref_meta["input_tokens"]))
                if alter_token:
                    toks[0] = int(str(toks[0])) + 1
                sp = cell / "token-stream.json"
                atomic_write_bytes(sp, canonical_json({"tokens_sha256": t_digest}))
                files.append(file_ref(sp))
                mp = cell / "training-metadata.json"
                atomic_write_bytes(
                    mp,
                    canonical_json(
                        dict(ref_meta)
                        | {
                            "input_tokens": toks,
                            "token_replay": {
                                "source_metadata": file_ref(ref_meta_path),
                                "tokens_sha256": t_digest,
                            },
                        }
                    ),
                )
                out = Path(tmp) / name / "corpus.json"
                atomic_write_bytes(
                    out,
                    canonical_json(
                        dict(ref_manifest)
                        | {"records": [dict(ref_row) | {"metadata": file_ref(mp), "files": files}]}
                    ),
                )
                return out

            self.assertEqual(
                replay_agreement(
                    inputs.corpus, make_replay("same", 0.0, False), hidden=geom.hidden
                )["decision"],
                "bit-identical",
            )
            self.assertFalse(
                replay_agreement(
                    inputs.corpus, make_replay("drift", 0.05, False), hidden=geom.hidden
                )["bit_identical"]
            )
            self.assertFalse(
                replay_agreement(
                    inputs.corpus, make_replay("retok", 0.0, True), hidden=geom.hidden
                )["identities_exact"]
            )


def test_cli_interruption_preserves_resumable_progress(tmp_path: Path) -> None:
    geom = tiny_geometry(layers=1)
    inputs = make_tiny_inputs(tmp_path, geometry=geom, records=2)
    spec: Record = {
        "source": str(inputs.source),
        "baseline": str(inputs.baseline),
        "vocabulary": str(inputs.vocabulary),
        "corpus": str(inputs.corpus),
        "geometry": geom.to_dict(),
        "slots": 4,
        "device": "cpu",
        "updates": 10000,
        "log_every": 1,
    }
    cfg = write_json(tmp_path / "train.json", spec)
    out = tmp_path / "interrupted"
    logs = out / "metrics.jsonl"
    with subprocess.Popen([sys.executable, "-m", "bitdraft", "train", cfg, out]) as process:
        try:
            deadline = time.monotonic() + 30
            while process.poll() is None and time.monotonic() < deadline:
                if logs.exists() and '"progress"' in logs.read_text():
                    process.send_signal(signal.SIGTERM)
                    break
                time.sleep(0.01)
            assert process.wait(timeout=10) == 75
        finally:
            if process.poll() is None:
                process.kill()
    stopped = read_json(out / "result.json")
    assert stopped["event"] == "interrupted" and stopped["outcome"] == "signal-stop"
    assert "export" not in stopped
    updates = integer(stopped["updates"])
    assert 0 < updates < integer(stopped["target_updates"]) == 10000
    parent = resolve_ref(stopped["checkpoint"], out)
    full = spec | {"updates": updates + 2}
    resume = full | {"mode": "resume", "parent": file_ref(parent)}
    recovered = run_training(TrainConfig.from_file(write_json(cfg, resume), tmp_path / "resumed"))
    whole = run_training(TrainConfig.from_file(write_json(cfg, full), tmp_path / "whole"))
    assert recovered["outcome"] == "budget-reached"
    assert recovered["last_loss"] == whole["last_loss"]
    assert record(recovered["export"])["sha256"] == record(whole["export"])["sha256"]


def test_resume_after_moving_fused_mixture(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    geom = tiny_geometry(layers=1)
    inputs = make_tiny_inputs(stage, geometry=geom)
    mixture = write_json(
        stage / "mixture.json",
        {
            "schema": "corpus-mixture-v1",
            "target_sha256": read_json(inputs.corpus)["target_sha256"],
            "components": [{"kind": "corpus-v1", "source": file_ref(inputs.corpus, stage)}],
        },
    )
    fuse_corpus(mixture, inputs.baseline, stage / "fused", device="cpu", geometry=geom)
    manifest = stage / "fused" / "mixture.json"
    spec: Record = {
        "source": file_ref(inputs.source, stage),
        "baseline": file_ref(inputs.baseline, stage),
        "vocabulary": file_ref(inputs.vocabulary, stage),
        "corpus": file_ref(manifest, stage),
        "geometry": geom.to_dict(),
        "device": "cpu",
        "updates": 2,
        "checkpoint_every": 1,
        "binary_update": "recompute",
        "telemetry": False,
    }
    whole = run_training(
        TrainConfig.from_file(write_json(stage / "train.json", spec), stage / "full")
    )
    checkpoint = stage / "full" / "checkpoints" / "step-0000001.pt"
    write_json(
        stage / "resume.json", spec | {"mode": "resume", "parent": file_ref(checkpoint, stage)}
    )
    moved = stage.rename(tmp_path / "moved")
    full = moved / "full"
    result = read_json(full / "result.json")
    assert resolve_ref(result["checkpoint"], full).is_file()
    resolve_ref(result["export"], full, verify=True)
    fused = moved / "fused"
    for manifest_path in (fused / "mixture.json", fused / "component-0" / "corpus.json"):
        data = read_json(manifest_path)
        resolve_ref(record(data["fusion"])["frozen_baseline"], manifest_path.parent, True)
        resolve_ref(data["source"], manifest_path.parent, True)
        assert str(stage) not in manifest_path.read_text()
    resumed = run_training(TrainConfig.from_file(moved / "resume.json", moved / "resumed"))
    assert resumed["last_loss"] == whole["last_loss"]
    assert record(resumed["clocks"])["dataset"] == record(spec["corpus"])["sha256"]
    assert record(resumed["binary_counts"])["adam"] == 1
    assert record(resumed["export"])["sha256"] == record(whole["export"])["sha256"]


def test_telemetry_single_pass_norm_and_packed_signs_bit_exact(tmp_path: Path) -> None:
    geom = tiny_geometry(layers=2)
    inputs = make_tiny_inputs(tmp_path / "inputs", geometry=geom, records=2)
    res_off = run_training(
        replace(_cfg(tmp_path / "off", inputs, telemetry=False), geometry=geom.to_dict())
    )
    res_on = run_training(
        replace(
            _cfg(tmp_path / "on", inputs, telemetry=True),
            geometry=geom.to_dict(),
            log_every=3,
        )
    )
    assert res_on["last_loss"] == res_off["last_loss"]
    assert record(res_on["export"])["sha256"] == record(res_off["export"])["sha256"]
    metrics = (tmp_path / "on" / "metrics.jsonl").read_text(encoding="utf-8")
    assert '"flipped"' in metrics and '"gradient_norms"' in metrics


def test_finite_array_exhaustive_fp16_and_span_supervision() -> None:
    from bitdraft.supervision import span_supervision
    from bitdraft.train.dataset import _finite_array

    all_u16 = np.arange(65536, dtype=np.uint16)
    all_f16 = all_u16.view(np.float16)
    finite_mask = np.isfinite(all_f16)
    assert _finite_array(all_f16[finite_mask])
    for bad in all_f16[~finite_mask][:32]:
        assert not _finite_array(np.array([0.0, bad, 1.0], dtype=np.float16))
    assert _finite_array(np.array([0.0, -0.0, 1.5, -3.4e38], dtype=np.float32))
    for bad32 in (np.float32("inf"), np.float32("-inf"), np.float32("nan")):
        assert not _finite_array(np.array([1.0, bad32], dtype=np.float32))

    tokens = tuple(range(40))
    spans = ((2, 20), (24, 34))
    positions = tuple(p for a, b in spans for p in range(a, b + 1))
    labels = tuple(tokens[p + 1] if p not in (10, 30) else 999 for p in positions)
    windows = span_supervision(
        "r1", tokens, spans, positions, labels, frozenset({30}), min_labels=3
    )
    assert windows
    assert all(len(w.labels) >= 3 and len(w.labels) <= 15 for w in windows)
    assert any(w.anchor == 2 and len(w.labels) == 9 for w in windows)
    assert all(w.anchor != 10 for w in windows)


def test_soft_target_kl_distillation_parity_gradients_and_validation(tmp_path: Path) -> None:
    import pytest

    from bitdraft.config import Distillation
    from bitdraft.io import file_ref, integer, write_json

    geom = tiny_geometry(layers=1)
    inputs = make_tiny_inputs(tmp_path / "inputs", geometry=geom, records=1)

    # 1. alpha=0.0 matches distillation=None bit-identically (recipe hash + export)
    cfg_none = replace(_cfg(tmp_path / "none", inputs), updates=2, geometry=geom.to_dict())
    cfg_zero = replace(
        cfg_none, output=tmp_path / "zero", distillation=Distillation(alpha=0.0, temperature=2.0)
    )
    assert cfg_none.recipe_hash() == cfg_zero.recipe_hash()
    res_none = run_training(cfg_none)
    res_zero = run_training(cfg_zero)
    assert res_none["last_loss"] == res_zero["last_loss"]
    assert record(res_none["export"])["sha256"] == record(res_zero["export"])["sha256"]
    assert "distillation" not in res_zero

    # 2. Missing soft.bin fails closed when KL is active
    cfg_kl_missing = replace(
        cfg_none,
        output=tmp_path / "missing",
        distillation=Distillation(alpha=0.5, temperature=2.0, top_k=4),
    )
    assert cfg_kl_missing.recipe_hash() != cfg_none.recipe_hash()
    with pytest.raises(ValueError, match="missing soft_targets metadata"):
        run_training(cfg_kl_missing)

    # 3. Attach a valid capture.cpp-layout soft.bin (k=4) to the corpus record
    corpus_data = read_json(inputs.corpus)
    row = record(sequence(corpus_data["records"])[0])
    meta_path = Path(str(record(row["metadata"])["path"]))
    meta = read_json(meta_path)
    positions = [integer(x) for x in sequence(meta["logit_positions"])]
    greedy = [integer(x) for x in sequence(meta["greedy_ids"])]
    k = 4
    soft_path = meta_path.parent / "soft.bin"

    def write_soft(ids: np.ndarray, lps: np.ndarray) -> None:
        buf = np.concatenate(
            [ids.astype(np.int32).view(np.uint8), lps.astype(np.float32).view(np.uint8)], axis=1
        )
        soft_path.write_bytes(buf.tobytes())
        files = [
            record(f)
            for f in sequence(row["files"])
            if not str(record(f)["path"]).endswith("soft.bin")
        ]
        files.append(file_ref(soft_path, inputs.corpus.parent))
        row["files"] = files
        meta["soft_targets"] = {"file": "soft.bin", "k": k, "positions": len(positions)}
        write_json(meta_path, meta)
        row["metadata"] = file_ref(meta_path, inputs.corpus.parent)
        write_json(inputs.corpus, corpus_data)

    rng = np.random.default_rng(7)
    n_pos = len(positions)
    vocab_size = load_w1m(
        inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom
    ).vocabulary.shape[0]
    ids = np.zeros((n_pos, k), dtype=np.int32)
    lps = np.zeros((n_pos, k), dtype=np.float32)
    for i, g in enumerate(greedy):
        others = [t for t in range(vocab_size) if t != g]
        chosen = [g, *rng.choice(others, size=k - 1, replace=False).tolist()]
        raw_logits = np.array([3.0, 2.0, 1.0, 0.2], dtype=np.float64) + rng.uniform(
            -0.1, 0.1, size=k
        )
        raw_logits.sort()
        raw_logits = raw_logits[::-1]
        log_z = float(np.log(np.exp(raw_logits).sum() + 0.5))
        ids[i] = chosen
        lps[i] = (raw_logits - log_z).astype(np.float32)
    write_soft(ids, lps)

    # 4. Run active KL training and verify runtime witness + distinct weights
    cfg_kl = replace(
        cfg_none,
        output=tmp_path / "kl",
        distillation=Distillation(alpha=0.5, temperature=2.0, top_k=4),
    )
    res_kl = run_training(cfg_kl)
    d_info = record(res_kl["distillation"])
    assert d_info["soft_positions_used"] == record(res_kl["clocks"])["observed_labels"]
    assert float(str(d_info["last_kl_loss"])) > 0.0
    assert record(res_kl["export"])["sha256"] != record(res_none["export"])["sha256"]

    # 5. Exact numerical check: group_loss matches explicit reference 0.5*CE + 0.5*T^2*KL
    with TrainingCorpus(inputs.corpus, shape=geom, slots=4, load_soft=True, verify=True) as corpus:
        model = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)
        trainer = Trainer(model, corpus, cfg_kl)
        cap, windows, _ = corpus.sample(0)
        got = trainer.group_loss(cap, windows[:2], slots=4)
        # Explicit reference on same inputs
        hidden = model.group_hidden(
            cap.features, cap.tokens, tuple(w.anchor for w in windows[:2]), 4, cap.fused
        )
        rows_idx, labels_t, weights_t = trainer._label_tensors(windows[:2], 4, 2)
        logits = model.scores(hidden.view(-1, hidden.shape[-1]).index_select(0, rows_idx))
        ce = torch.nn.functional.cross_entropy(logits, labels_t, reduction="none")
        assert (
            cap.soft_index is not None
            and cap.soft_ids is not None
            and cap.soft_logprobs is not None
        )
        s_rows = [
            cap.soft_index[w.anchor + off]
            for w in windows[:2]
            for off in range(min(len(w.labels), 3))
        ]
        t_ids = cap.soft_ids[s_rows].long()
        t_lp = cap.soft_logprobs[s_rows].float() / 2.0
        kl = (
            torch.softmax(t_lp, dim=-1)
            * (
                torch.log_softmax(t_lp, dim=-1)
                - torch.log_softmax(logits.float() / 2.0, dim=-1).gather(-1, t_ids)
            )
        ).sum(dim=-1) * 4.0
        ref = ((0.5 * ce + 0.5 * kl) * weights_t).sum()
        assert torch.allclose(got, ref.detach(), atol=1e-5)

    # 6. Fail-closed validation checks on corrupt soft.bin
    bad_ids = ids.copy()
    bad_ids[0, 0] = (bad_ids[0, 0] + 1) % vocab_size
    write_soft(bad_ids, lps)
    with pytest.raises(ValueError, match="top-1 id disagrees"):
        with TrainingCorpus(inputs.corpus, shape=geom, slots=4, load_soft=True, verify=True) as c:
            c.sample(0)

    bad_lps = lps.copy()
    bad_lps[0, 0], bad_lps[0, 1] = bad_lps[0, 1], bad_lps[0, 0]
    write_soft(ids, bad_lps)
    with pytest.raises(ValueError, match="not descending"):
        with TrainingCorpus(inputs.corpus, shape=geom, slots=4, load_soft=True, verify=True) as c:
            c.sample(0)

    pos_lps = lps.copy()
    pos_lps[0, 0] = 0.5
    write_soft(ids, pos_lps)
    with pytest.raises(ValueError, match="positive soft target"):
        with TrainingCorpus(inputs.corpus, shape=geom, slots=4, load_soft=True, verify=True) as c:
            c.sample(0)


def test_t01_t02_t04_t12_checkpoint_recovery_safety(tmp_path: Path) -> None:
    import pytest

    geom = tiny_geometry(layers=1)
    inputs = make_tiny_inputs(tmp_path / "inputs", geometry=geom, records=2)
    cfg = replace(_cfg(tmp_path / "base", inputs), updates=2, geometry=geom.to_dict())
    model_init = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)

    with TrainingCorpus(
        inputs.corpus, seed=8101, grouping=cfg.grouping, shape=geom, slots=4
    ) as corpus:
        trainer = Trainer(copy.deepcopy(model_init), corpus, cfg)
        trainer.step()
        trainer.step()
        assert trainer.updates == 2 and trainer.optimizer_age == 2
        ckpt2 = trainer.save_checkpoint()

        # T01: continue with updates == cfg.updates rejected before creating metrics/result/export
        cont_out = tmp_path / "cont-exhausted"
        cont_cfg = replace(cfg, output=cont_out, mode="continue", parent=ckpt2, updates=2)
        t_cont = Trainer(copy.deepcopy(model_init), corpus, cont_cfg)
        t_cont.restore(ckpt2, mode="continue")
        assert t_cont.optimizer_age == 2
        with pytest.raises(ValueError, match="already reached requested update budget"):
            t_cont.train()
        assert not (cont_out / "metrics.jsonl").exists()
        assert not (cont_out / "result.json").exists()
        assert not (cont_out / "exports").exists()

        # T01: branch with updates >= cfg.updates rejected before output/export
        branch_out = tmp_path / "branch-exhausted"
        branch_sched = Schedule(decay="constant", start_update=1)
        branch_cfg = replace(
            cfg,
            output=branch_out,
            mode="branch",
            parent=ckpt2,
            updates=2,
            optimization=Optimization(
                step_sizes=default_step_sizes(), schedule=branch_sched, latent_multiple=3.0
            ),
        )
        t_br = Trainer(copy.deepcopy(model_init), corpus, branch_cfg)
        t_br.restore(ckpt2, mode="branch")
        assert t_br.updates == 2 and t_br.optimizer_age == 0
        with pytest.raises(ValueError, match="already reached requested update budget"):
            t_br.train()
        assert not (branch_out / "metrics.jsonl").exists()

        # T01: equal-budget resume SUCCEEDS and proceeds directly to finalization/export
        eq_out = tmp_path / "eq-resume"
        eq_cfg = replace(cfg, output=eq_out, mode="resume", parent=ckpt2, updates=2)
        eq_res = run_training(eq_cfg)
        assert eq_res["outcome"] == "budget-reached"
        assert eq_res["updates"] == 2
        assert Path(str(record(eq_res["export"])["path"])).is_file()

        # T02 + T12: model identities, plain mismatch, and reference-mode latent bounds checked pre-copy
        probe_model = copy.deepcopy(model_init)
        probe_trainer = Trainer(probe_model, corpus, cfg)
        norm_version = probe_model.output_norm._version
        for fault_name, mutator in (
            ("source", lambda s: s["resume_inputs"].__setitem__("source", "0" * 64)),
            ("baseline", lambda s: s["resume_inputs"].__setitem__("baseline", "0" * 64)),
            ("vocabulary", lambda s: s["resume_inputs"].__setitem__("vocabulary", "0" * 64)),
            ("plain", lambda s: s.__setitem__("plain", True)),
            (
                "latent_bound_ref",
                lambda s: s["model"]["blocks.0.gate.latent_sign"].fill_(2.5),
            ),
        ):
            state = torch.load(ckpt2, weights_only=True)
            mutator(state)
            bad_ckpt = tmp_path / f"bad-{fault_name}.pt"
            torch.save(state, bad_ckpt)
            for mode in ("resume", "continue", "branch"):
                with pytest.raises(ValueError, match="checkpoint"):
                    probe_trainer.restore(bad_ckpt, mode=mode)
                assert probe_model.output_norm._version == norm_version

        # T02: optimizer_age tracks empty Adam cleanly (branch=0 allowed, continue>0 rejected, legacy>0 rejected)
        br_run_cfg = replace(
            cfg,
            output=tmp_path / "branch-live",
            mode="branch",
            parent=ckpt2,
            updates=5,
            optimization=Optimization(
                step_sizes=default_step_sizes(),
                schedule=Schedule(decay="constant", start_update=1),
                latent_multiple=3.0,
            ),
        )
        t_br2 = Trainer(copy.deepcopy(model_init), corpus, br_run_cfg)
        t_br2.restore(ckpt2, mode="branch")
        assert t_br2.updates == 2 and t_br2.cursor == 0 and t_br2.optimizer_age == 0
        br_ckpt0 = t_br2.save_checkpoint()
        t_br2_check = Trainer(copy.deepcopy(model_init), corpus, br_run_cfg)
        t_br2_check.restore(br_ckpt0, mode="continue")
        assert t_br2_check.optimizer_age == 0 and not t_br2_check.optimizer.state

        # Empty Adam with nonzero optimizer_age rejected even when cursor == 0 (e.g. after continue)
        t_cont2 = Trainer(copy.deepcopy(model_init), corpus, replace(cfg, updates=5))
        t_cont2.restore(ckpt2, mode="continue")
        cont_ckpt0 = t_cont2.save_checkpoint()
        damaged_cont = torch.load(cont_ckpt0, weights_only=True)
        damaged_cont["optimizer"]["state"] = {}
        damaged_cont_path = tmp_path / "damaged-cont-empty-adam.pt"
        torch.save(damaged_cont, damaged_cont_path)
        with pytest.raises(ValueError, match="checkpoint Adam state missing"):
            Trainer(copy.deepcopy(model_init), corpus, replace(cfg, updates=5)).restore(
                damaged_cont_path, mode="continue"
            )
        # Legacy checkpoint without optimizer_age and nonzero updates also rejects empty Adam
        del damaged_cont["optimizer_age"]
        legacy_empty_path = tmp_path / "legacy-empty-adam.pt"
        torch.save(damaged_cont, legacy_empty_path)
        with pytest.raises(ValueError, match="checkpoint Adam state missing"):
            Trainer(copy.deepcopy(model_init), corpus, replace(cfg, updates=5)).restore(
                legacy_empty_path, mode="continue"
            )

        # T04: pre-save Adam validation fails before writing to disk or pruning old checkpoints
        prune_out = tmp_path / "prune-guard"
        prune_cfg = replace(cfg, output=prune_out, keep_checkpoints=1, updates=5)
        t_prune = Trainer(copy.deepcopy(model_init), corpus, prune_cfg)
        t_prune.step()
        first_saved = t_prune.save_checkpoint()
        t_prune.step()
        first_param = next(iter(t_prune.optimizer.state))
        t_prune.optimizer.state[first_param]["exp_avg"].fill_(float("nan"))
        with pytest.raises(ValueError, match="invalid checkpoint Adam moment"):
            t_prune.save_checkpoint()
        assert first_saved.is_file()
        assert not (prune_out / "checkpoints" / "step-0000002.pt").exists()


def test_t03_idempotent_checkpoint_and_final_ckpt_before_dev(
    tmp_path: Path, monkeypatch: object
) -> None:
    import pytest

    import bitdraft.train.trainer as trainer_mod

    mp = cast(pytest.MonkeyPatch, monkeypatch)
    geom = tiny_geometry(layers=1)
    inputs = make_tiny_inputs(tmp_path / "inputs", geometry=geom, records=1)
    out = tmp_path / "run"
    cfg = replace(
        _cfg(out, inputs),
        updates=2,
        dev_corpus=inputs.dev_corpus,
        dev_every=1,
        checkpoint_every=1,
        geometry=geom.to_dict(),
    )

    # 1. Final checkpoint is committed BEFORE final evaluate_dev runs (so DEV crash is resumable)
    dev_calls: list[int] = []

    def fail_on_final_dev(
        model: object, dev_corpus: Path, slots: int | None = None, device: str = "cuda"
    ) -> Record:
        dev_calls.append(len(dev_calls) + 1)
        if len(dev_calls) == 2:
            assert (out / "checkpoints" / "step-0000002.pt").is_file()
            raise RuntimeError("injected final dev failure")
        return {"windows": 1, "labels": 3, "mean_loss": 1.0, "top1": 0.5, "slots": slots or 4}

    mp.setattr(trainer_mod, "evaluate_dev", fail_on_final_dev)
    with pytest.raises(RuntimeError, match="injected final dev failure"):
        run_training(cfg)
    final_ckpt = out / "checkpoints" / "step-0000002.pt"
    assert final_ckpt.is_file()
    pinned_bytes = final_ckpt.read_bytes()

    # 2. Equal-budget resume into SAME output dir reuses final_ckpt without overwriting it
    mp.setattr(trainer_mod, "evaluate_dev", evaluate_dev)
    save_calls: list[int] = []
    orig_save = Trainer.save_checkpoint

    def spy_save(self: Trainer, path: Path | None = None) -> Path:
        save_calls.append(self.updates)
        return orig_save(self, path)

    mp.setattr(Trainer, "save_checkpoint", spy_save)
    resumed = run_training(replace(cfg, mode="resume", parent=final_ckpt, updates=2))
    assert resumed["outcome"] == "budget-reached"
    assert save_calls == []
    assert final_ckpt.read_bytes() == pinned_bytes

    # 3. SIGTERM during periodic evaluate_dev skips periodic checkpoint_every save and saves once on interrupt
    sig_out = tmp_path / "sig-dev"
    sig_cfg = replace(cfg, output=sig_out, updates=4, dev_every=1, checkpoint_every=1)
    save_calls.clear()

    def sigterm_during_dev(
        model: object, dev_corpus: Path, slots: int | None = None, device: str = "cuda"
    ) -> Record:
        import os

        os.kill(os.getpid(), signal.SIGTERM)
        return {"windows": 1, "labels": 3, "mean_loss": 1.0, "top1": 0.5, "slots": slots or 4}

    mp.setattr(trainer_mod, "evaluate_dev", sigterm_during_dev)
    stopped = run_training(sig_cfg)
    assert stopped["outcome"] == "signal-stop"
    assert stopped["updates"] == 1
    assert save_calls == [1]


def test_t06_evaluate_dev_checkpoint_and_pin_verification(tmp_path: Path) -> None:
    import pytest

    from bitdraft.train.diagnostics import evaluate_dev_checkpoint

    geom = tiny_geometry(layers=1, slots=8)
    inputs = make_tiny_inputs(tmp_path / "inputs", geometry=geom, records=1)
    cfg = replace(_cfg(tmp_path / "run", inputs), updates=2, geometry=geom.to_dict())
    res = run_training(cfg)
    ckpt = Path(str(res["checkpoint"]))

    # Default slots clamps to model.geometry.slots (8 < 16)
    init_eval = evaluate_dev_checkpoint(cfg, inputs.dev_corpus)
    assert init_eval["slots"] == 8
    assert record(init_eval["evaluated_weights"])["kind"] == "initialization"

    # Checkpoint evaluation restores trained weights without loading training corpus
    missing_corpus_cfg = replace(cfg, corpus=tmp_path / "nonexistent-corpus.json")
    ckpt_eval = evaluate_dev_checkpoint(missing_corpus_cfg, inputs.dev_corpus, checkpoint=ckpt)
    assert ckpt_eval["slots"] == 8
    ew = record(ckpt_eval["evaluated_weights"])
    assert ew["kind"] == "checkpoint" and ew["updates"] == 2
    assert ckpt_eval["mean_loss"] != init_eval["mean_loss"]

    # Rejects tampered SHA-256 pin in training-diagnostics-v1 spec
    dev_spec = write_json(
        tmp_path / "dev-spec.json",
        {
            "schema": "training-diagnostics-v1",
            "corpus": file_ref(inputs.dev_corpus, tmp_path) | {"sha256": "0" * 64},
            "windows": [],
        },
    )
    with pytest.raises(ValueError, match="sha256 mismatch"):
        evaluate_dev_checkpoint(cfg, dev_spec, checkpoint=ckpt)

    # Rejects fused DEV corpus whose fusion_sha256 disagrees with model.fusion.operand
    fused_train_res = fuse_corpus(
        inputs.corpus,
        inputs.baseline,
        tmp_path / "fused-dev",
        dtype="f16",
        rows=8,
        device="cpu",
        geometry=geom,
    )
    fused_src = Path(str(record(fused_train_res["corpus"])["path"]))
    fused_raw = read_json(fused_src)
    fused_dev_manifest = write_json(
        fused_src.with_name("dev-fused.json"),
        fused_raw
        | {
            "records": [
                dict(record(sequence(fused_raw["records"])[0]))
                | {"id": "dev-fused-0", "role": "dev"}
            ]
        },
    )
    model = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)
    ok_fused = evaluate_dev(model, fused_dev_manifest, device="cpu")
    assert ok_fused["slots"] == 8
    with torch.no_grad():
        model.fusion.operand.add_(0.25)
    with pytest.raises(ValueError, match="fusion table identities differ"):
        evaluate_dev(model, fused_dev_manifest, device="cpu")


def test_t18_plain_control_train_checkpoint_resume_export_parity(tmp_path: Path) -> None:
    geom = tiny_geometry(layers=1)
    inputs = make_tiny_inputs(tmp_path / "inputs", geometry=geom, records=2)
    base_spec: Record = {
        "source": file_ref(inputs.source, tmp_path),
        "baseline": file_ref(inputs.baseline, tmp_path),
        "vocabulary": file_ref(inputs.vocabulary, tmp_path),
        "corpus": file_ref(inputs.corpus, tmp_path),
        "table_quantizer": file_ref(inputs.quantizer, tmp_path),
        "geometry": geom.to_dict(),
        "plain": True,
        "device": "cpu",
        "seed": 8101,
        "slots": 4,
        "updates": 4,
        "checkpoint_every": 2,
        "keep_checkpoints": 4,
        "telemetry": False,
    }
    whole_cfg = TrainConfig.from_file(
        write_json(tmp_path / "plain-whole.json", base_spec), tmp_path / "whole"
    )
    whole = run_training(whole_cfg)
    mid_ckpt = tmp_path / "whole" / "checkpoints" / "step-0000002.pt"
    assert mid_ckpt.is_file()

    resume_cfg = TrainConfig.from_file(
        write_json(
            tmp_path / "plain-resume.json",
            base_spec | {"mode": "resume", "parent": file_ref(mid_ckpt, tmp_path)},
        ),
        tmp_path / "resumed",
    )
    resumed = run_training(resume_cfg)

    assert resumed["last_loss"] == whole["last_loss"]
    assert record(resumed["export"])["format"] == "plain"
    assert record(resumed["export"])["sha256"] == record(whole["export"])["sha256"]
    assert (
        Path(str(record(resumed["export"])["path"])).read_bytes()
        == Path(str(record(whole["export"])["path"])).read_bytes()
    )
    whole_final = torch.load(Path(str(whole["checkpoint"])), weights_only=True)
    resumed_final = torch.load(Path(str(resumed["checkpoint"])), weights_only=True)
    assert whole_final["plain"] is True and resumed_final["plain"] is True
    assert whole_final["optimizer_age"] == resumed_final["optimizer_age"] == 4
    for name, tensor in whole_final["model"].items():
        assert torch.equal(tensor, resumed_final["model"][name]), name
    for idx, state_entry in whole_final["optimizer"]["state"].items():
        for key in ("step", "exp_avg", "exp_avg_sq"):
            assert torch.equal(state_entry[key], resumed_final["optimizer"]["state"][idx][key]), (
                f"{idx}.{key}"
            )


def test_wave2_t02_t06_legacy_schemas_save_validation_and_branch_clear(tmp_path: Path) -> None:
    import pytest

    from bitdraft.train.diagnostics import evaluate_dev_checkpoint

    geom = tiny_geometry(layers=1)
    inputs = make_tiny_inputs(tmp_path / "inputs", geometry=geom, records=2)
    cfg = replace(_cfg(tmp_path / "base", inputs), updates=4, geometry=geom.to_dict())
    model_init = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)

    with TrainingCorpus(
        inputs.corpus, seed=8101, grouping=cfg.grouping, shape=geom, slots=4
    ) as corpus:
        src = Trainer(copy.deepcopy(model_init), corpus, cfg)
        src.step()
        src.step()
        valid_ckpt = src.save_checkpoint()

        # 1. Pre-save validation rejects negative exp_avg_sq before writing or pruning
        prune_out = tmp_path / "neg-var-save"
        t_neg = Trainer(
            copy.deepcopy(model_init),
            corpus,
            replace(cfg, output=prune_out, keep_checkpoints=1),
        )
        t_neg.step()
        kept_ckpt = t_neg.save_checkpoint()
        t_neg.step()
        first_param = next(iter(t_neg.optimizer.state))
        t_neg.optimizer.state[first_param]["exp_avg_sq"].fill_(-1e-4)
        with pytest.raises(ValueError, match="invalid checkpoint Adam moment"):
            t_neg.save_checkpoint()
        assert kept_ckpt.is_file()
        assert not (prune_out / "checkpoints" / "step-0000002.pt").exists()

        # 2. Legacy schemas (3, 4, 5) enforce the EXACT same strict identity and optimizer checks
        #    in BOTH trainer.restore (resume, continue, branch) AND evaluate_dev_checkpoint
        restore_modes: tuple[Literal["resume", "continue", "branch"], ...] = (
            "resume",
            "continue",
            "branch",
        )
        for legacy_schema in (3, 4, 5):
            base_legacy = torch.load(valid_ckpt, weights_only=True)
            base_legacy["schema"] = legacy_schema
            ok_legacy = tmp_path / f"legacy-ok-s{legacy_schema}.pt"
            torch.save(base_legacy, ok_legacy)
            for mode in restore_modes:
                t_ok = Trainer(copy.deepcopy(model_init), corpus, cfg)
                t_ok.restore(ok_legacy, mode=mode)
            ev_ok = evaluate_dev_checkpoint(cfg, inputs.dev_corpus, checkpoint=ok_legacy)
            assert record(ev_ok["evaluated_weights"])["updates"] == 2

            faults: list[tuple[str, object]] = [
                ("missing_plain", lambda s: s.pop("plain")),
                ("wrong_plain", lambda s: s.__setitem__("plain", True)),
                ("missing_identity", lambda s: s.pop("resume_inputs")),
                ("wrong_source", lambda s: s["resume_inputs"].__setitem__("source", "0" * 64)),
                ("wrong_baseline", lambda s: s["resume_inputs"].__setitem__("baseline", "0" * 64)),
                (
                    "wrong_vocab",
                    lambda s: s["resume_inputs"].__setitem__("vocabulary", "0" * 64),
                ),
                ("missing_optimizer", lambda s: s.pop("optimizer")),
                (
                    "empty_adam_legacy",
                    lambda s: (
                        s.pop("optimizer_age", None),
                        s["optimizer"].__setitem__("state", {}),
                    ),
                ),
                (
                    "nan_exp_avg",
                    lambda s: s["optimizer"]["state"][0]["exp_avg"].fill_(float("nan")),
                ),
                (
                    "neg_exp_avg_sq",
                    lambda s: s["optimizer"]["state"][0]["exp_avg_sq"].fill_(-0.5),
                ),
                (
                    "bad_shape",
                    lambda s: s["optimizer"]["state"][0].__setitem__(
                        "exp_avg", torch.zeros((1,), dtype=torch.float32)
                    ),
                ),
            ]
            for fault_name, mutator in faults:
                state = torch.load(ok_legacy, weights_only=True)
                mutator(state)  # type: ignore[operator]
                bad_path = tmp_path / f"legacy-s{legacy_schema}-{fault_name}.pt"
                torch.save(state, bad_path)
                for mode in restore_modes:
                    probe = copy.deepcopy(model_init)
                    t_probe = Trainer(probe, corpus, cfg)
                    ver = probe.output_norm._version
                    with pytest.raises(ValueError, match="checkpoint"):
                        t_probe.restore(bad_path, mode=mode)
                    assert probe.output_norm._version == ver
                with pytest.raises(ValueError, match="checkpoint"):
                    evaluate_dev_checkpoint(cfg, inputs.dev_corpus, checkpoint=bad_path)

        # 3. T02 branch clears pre-existing optimizer state and accounting on an already-stepped trainer
        reused = Trainer(copy.deepcopy(model_init), corpus, cfg)
        reused.step()
        reused.step()
        assert bool(reused.optimizer.state) and reused.optimizer_age == 2
        assert reused.pieces > 0 and reused.clocks.observed_labels > 0
        assert isinstance(reused.last_loss, float)
        reused.restore(valid_ckpt, mode="branch")
        assert not reused.optimizer.state
        assert reused.optimizer_age == 0
        assert reused.cursor == 0
        assert reused.updates == 0
        assert cast(float | None, reused.last_loss) is None
        assert reused.pieces == 0
        assert reused.clocks.observed_labels == 0

        fresh_branch = Trainer(copy.deepcopy(model_init), corpus, cfg)
        fresh_branch.restore(valid_ckpt, mode="branch")
        torch.manual_seed(999)
        loss_reused = reused.step()
        torch.manual_seed(999)
        loss_fresh = fresh_branch.step()
        assert loss_reused == loss_fresh
        for p_r, p_f in zip(
            reused.model.parameters(), fresh_branch.model.parameters(), strict=True
        ):
            assert torch.equal(p_r.detach(), p_f.detach())


def test_wave2_t03_signal_stop_at_final_update_before_pending_dev(
    tmp_path: Path, monkeypatch: object
) -> None:
    import os

    import pytest

    import bitdraft.train.trainer as trainer_mod

    mp = cast(pytest.MonkeyPatch, monkeypatch)
    geom = tiny_geometry(layers=1)
    inputs = make_tiny_inputs(tmp_path / "inputs", geometry=geom, records=1)
    out = tmp_path / "sig-final"
    cfg = replace(
        _cfg(out, inputs),
        updates=2,
        dev_corpus=inputs.dev_corpus,
        dev_every=0,
        geometry=geom.to_dict(),
    )

    orig_step = Trainer.step
    dev_calls: list[int] = []

    def spy_dev(*args: object, **kwargs: object) -> Record:
        dev_calls.append(1)
        return evaluate_dev(*args, **kwargs)  # type: ignore[arg-type]

    def step_then_sigterm_on_final(self: Trainer) -> float:
        loss = orig_step(self)
        if self.updates == self.config.updates:
            os.kill(os.getpid(), signal.SIGTERM)
        return loss

    mp.setattr(Trainer, "step", step_then_sigterm_on_final)
    mp.setattr(trainer_mod, "evaluate_dev", spy_dev)

    stopped = run_training(cfg)
    assert stopped["event"] == "interrupted"
    assert stopped["outcome"] == "signal-stop"
    assert stopped["updates"] == 2 and stopped["target_updates"] == 2
    assert "export" not in stopped
    assert not dev_calls
    assert not (out / "exports").exists()

    saved_res = read_json(out / "result.json")
    assert saved_res["outcome"] == "signal-stop"
    assert not Path(str(saved_res["checkpoint"])).is_absolute()
    final_ckpt = resolve_ref(saved_res["checkpoint"], out)
    assert final_ckpt.is_file()

    # Equal-budget resume restores final_ckpt, runs the pending final DEV eval, exports, and completes
    mp.setattr(Trainer, "step", orig_step)
    resumed = run_training(replace(cfg, mode="resume", parent=final_ckpt, updates=2))
    assert resumed["event"] == "complete"
    assert resumed["outcome"] == "budget-reached"
    assert len(dev_calls) == 1
    assert Path(str(record(resumed["export"])["path"])).is_file()
    assert '"event":"dev"' in (out / "metrics.jsonl").read_text(encoding="utf-8")
    assert resumed["target_sha256"] == read_json(inputs.corpus)["target_sha256"]
    assert "isolation_receipt_sha256" in resumed


def test_wave2_e04_and_clearance_bundle_seam(tmp_path: Path, monkeypatch: object) -> None:
    import pytest

    import bitdraft.train.dataset as dataset_mod

    mp = cast(pytest.MonkeyPatch, monkeypatch)
    geom = tiny_geometry(layers=1)
    inputs = make_tiny_inputs(tmp_path / "inputs", geometry=geom, records=2)
    bundle = tmp_path / "clearance.json"
    bundle.write_text('{"schema": "worker-clearance-v1"}\n', encoding="utf-8")
    bundle_sha = str(file_ref(bundle, tmp_path)["sha256"])

    guard_calls: list[dict[str, object]] = []
    fake_digest = "ab" * 32

    class _SpyScreenGuard:
        def __init__(
            self,
            protected: set[str],
            purpose: str | None = None,
            *,
            clearance_bundle: Path | None = None,
            clearance_bundle_sha256: str | None = None,
            clearance_phase: str | None = None,
        ) -> None:
            guard_calls.append(
                {
                    "purpose": purpose,
                    "clearance_bundle": clearance_bundle,
                    "clearance_bundle_sha256": clearance_bundle_sha256,
                    "clearance_phase": clearance_phase,
                }
            )
            self.screened = False
            self.used: set[str] = set()
            self.clearance_digest: str | None = fake_digest

        def check(self, *args: object, **kwargs: object) -> None:
            pass

    mp.setattr(dataset_mod, "ScreenGuard", _SpyScreenGuard)
    cfg = replace(
        _cfg(tmp_path / "out", inputs),
        updates=1,
        geometry=geom.to_dict(),
        clearance_bundle=bundle,
        clearance_bundle_sha256=bundle_sha,
    )
    summary = run_training(cfg)
    assert guard_calls == [
        {
            "purpose": "fit",
            "clearance_bundle": bundle,
            "clearance_bundle_sha256": bundle_sha,
            "clearance_phase": "train",
        }
    ]
    assert summary["target_sha256"] == read_json(inputs.corpus)["target_sha256"]
    assert summary["isolation_receipt_sha256"] == fake_digest
    saved = read_json(cfg.output / "result.json")
    assert saved["target_sha256"] == summary["target_sha256"]
    assert saved["isolation_receipt_sha256"] == fake_digest

    # Also verify calibrated portable clearance requires calibration_clearance_bundle,
    # routes distinct fit vs calibration bundles, and rejects mismatched isolation_digest.
    cal_bundle = tmp_path / "cal-clearance.json"
    cal_bundle.write_text('{"schema": "worker-clearance-v1", "cal": true}\n', encoding="utf-8")
    cal_bundle_sha = str(file_ref(cal_bundle, tmp_path)["sha256"])

    guard_calls.clear()
    digests_by_purpose: dict[str | None, str] = {"fit": fake_digest, "calibration": fake_digest}

    class _SpyScreenedGuard:
        def __init__(
            self,
            protected: set[str],
            purpose: str | None = None,
            *,
            clearance_bundle: Path | None = None,
            clearance_bundle_sha256: str | None = None,
            clearance_phase: str | None = None,
        ) -> None:
            guard_calls.append(
                {
                    "purpose": purpose,
                    "clearance_bundle": clearance_bundle,
                    "clearance_bundle_sha256": clearance_bundle_sha256,
                    "clearance_phase": clearance_phase,
                }
            )
            self.screened = True
            self.used: set[str] = {f"used-{purpose}"}
            self.clearance_digest: str | None = digests_by_purpose.get(purpose, fake_digest)

        def check(self, *args: object, **kwargs: object) -> None:
            pass

    mp.setattr(dataset_mod, "ScreenGuard", _SpyScreenedGuard)
    raw_c = read_json(inputs.corpus)
    fit_c = write_json(tmp_path / "fit-c.json", raw_c | {"protected": ["used-calibration"]})
    cal_c = write_json(tmp_path / "cal-c.json", raw_c | {"protected": ["used-fit"]})
    cfg_cal_missing_bundle = replace(
        cfg,
        output=tmp_path / "out-cal-missing",
        corpus=fit_c,
        calibration=Sample(1, 2, 7),
        calibration_corpus=cal_c,
    )
    with pytest.raises(
        ValueError,
        match="portable training with calibration_corpus requires calibration_clearance_bundle",
    ):
        run_training(cfg_cal_missing_bundle)

    guard_calls.clear()
    cfg_cal = replace(
        cfg_cal_missing_bundle,
        output=tmp_path / "out-cal",
        calibration_clearance_bundle=cal_bundle,
        calibration_clearance_bundle_sha256=cal_bundle_sha,
    )
    run_training(cfg_cal)
    assert guard_calls == [
        {
            "purpose": "fit",
            "clearance_bundle": bundle,
            "clearance_bundle_sha256": bundle_sha,
            "clearance_phase": "train",
        },
        {
            "purpose": "calibration",
            "clearance_bundle": cal_bundle,
            "clearance_bundle_sha256": cal_bundle_sha,
            "clearance_phase": "train",
        },
    ]

    # Mismatched isolation receipts between fit and calibration must be rejected
    digests_by_purpose["calibration"] = "cd" * 32
    with pytest.raises(ValueError, match="isolation receipts disagree"):
        run_training(replace(cfg_cal, output=tmp_path / "out-cal-mismatch"))


def test_wave3_adam_group_strict_validation_and_restore_sanitization(tmp_path: Path) -> None:
    import pytest

    from bitdraft.train.diagnostics import evaluate_dev_checkpoint

    geom = tiny_geometry(layers=1)
    inputs = make_tiny_inputs(tmp_path / "inputs", geometry=geom, records=1)
    cfg = replace(_cfg(tmp_path / "base", inputs), updates=4, geometry=geom.to_dict())
    model_init = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)

    with TrainingCorpus(
        inputs.corpus, seed=8101, grouping=cfg.grouping, shape=geom, slots=4
    ) as corpus:
        src = Trainer(copy.deepcopy(model_init), corpus, cfg)
        src.step()
        valid_ckpt = src.save_checkpoint()

        bad_group_mutations: list[tuple[str, object]] = [
            ("differentiable_true", lambda g: g.__setitem__("differentiable", True)),
            ("differentiable_int0", lambda g: g.__setitem__("differentiable", 0)),
            ("amsgrad_int0", lambda g: g.__setitem__("amsgrad", 0)),
            ("maximize_int0", lambda g: g.__setitem__("maximize", 0)),
            ("capturable_true", lambda g: g.__setitem__("capturable", True)),
            ("capturable_int0", lambda g: g.__setitem__("capturable", 0)),
            ("foreach_int1", lambda g: g.__setitem__("foreach", 1)),
            ("foreach_int0", lambda g: g.__setitem__("foreach", 0)),
            ("fused_int0", lambda g: g.__setitem__("fused", 0)),
            ("decoupled_false", lambda g: g.__setitem__("decoupled_weight_decay", False)),
            ("decoupled_int1", lambda g: g.__setitem__("decoupled_weight_decay", 1)),
            ("lr_bool", lambda g: g.__setitem__("lr", True)),
            ("lr_neg", lambda g: g.__setitem__("lr", -1e-4)),
            ("lr_nan", lambda g: g.__setitem__("lr", float("nan"))),
            ("betas_one", lambda g: g.__setitem__("betas", (0.9, 1.0))),
            ("betas_neg", lambda g: g.__setitem__("betas", (-0.1, 0.999))),
            ("betas_bool", lambda g: g.__setitem__("betas", (False, 0.999))),
            ("betas_len1", lambda g: g.__setitem__("betas", (0.9,))),
            ("eps_zero", lambda g: g.__setitem__("eps", 0.0)),
            ("eps_bool", lambda g: g.__setitem__("eps", True)),
            ("wd_neg", lambda g: g.__setitem__("weight_decay", -0.01)),
            ("wd_bool", lambda g: g.__setitem__("weight_decay", False)),
            ("extra_key", lambda g: g.__setitem__("bogus_flag", True)),
            ("params_bool", lambda g: g["params"].__setitem__(0, False)),
        ]
        restore_modes: tuple[Literal["resume", "continue", "branch"], ...] = (
            "resume",
            "continue",
            "branch",
        )
        for schema in ("checkpoint-v2", 3, 4, 5):
            for label, mutate in bad_group_mutations:
                state = torch.load(valid_ckpt, weights_only=True)
                state["schema"] = schema
                mutate(state["optimizer"]["param_groups"][0])  # type: ignore[operator]
                bad_ckpt = tmp_path / f"adam-{schema}-{label}.pt"
                torch.save(state, bad_ckpt)
                for mode in restore_modes:
                    t_probe = Trainer(copy.deepcopy(model_init), corpus, cfg)
                    with pytest.raises(ValueError, match="checkpoint"):
                        t_probe.restore(bad_ckpt, mode=mode)
                with pytest.raises(ValueError, match="checkpoint"):
                    evaluate_dev_checkpoint(cfg, inputs.dev_corpus, checkpoint=bad_ckpt)

        # Sanitization test: legacy checkpoint omitting optional execution keys or using
        # foreach=True / fused=False restores fresh execution flags and steps cleanly.
        legacy_state = torch.load(valid_ckpt, weights_only=True)
        for grp in legacy_state["optimizer"]["param_groups"]:
            grp.pop("differentiable", None)
            grp.pop("capturable", None)
            grp.pop("decoupled_weight_decay", None)
            grp["foreach"] = True
            grp["fused"] = False
        legacy_ckpt = tmp_path / "adam-legacy-flags.pt"
        torch.save(legacy_state, legacy_ckpt)

        san_modes: tuple[Literal["resume", "continue"], ...] = ("resume", "continue")
        for san_mode in san_modes:
            restored = Trainer(copy.deepcopy(model_init), corpus, cfg)
            fresh_template = [
                record(g)
                for g in sequence(cast(Record, restored.optimizer.state_dict())["param_groups"])
            ]
            restored.restore(legacy_ckpt, mode=san_mode)
            for got_grp, fresh_grp in zip(
                restored.optimizer.param_groups, fresh_template, strict=True
            ):
                for key in (
                    "differentiable",
                    "amsgrad",
                    "maximize",
                    "capturable",
                    "foreach",
                    "fused",
                    "decoupled_weight_decay",
                ):
                    assert got_grp[key] is fresh_grp[key], f"{san_mode}.{key}"
            loss = restored.step()
            assert np.isfinite(loss)


def test_wave3_t03_signal_stop_during_final_torch_save_skips_dev_and_export(
    tmp_path: Path, monkeypatch: object
) -> None:
    import os

    import pytest

    import bitdraft.train.trainer as trainer_mod

    mp = cast(pytest.MonkeyPatch, monkeypatch)
    geom = tiny_geometry(layers=1)
    inputs = make_tiny_inputs(tmp_path / "inputs", geometry=geom, records=1)
    out = tmp_path / "sig-during-save"
    cfg = replace(
        _cfg(out, inputs),
        updates=2,
        dev_corpus=inputs.dev_corpus,
        dev_every=0,
        geometry=geom.to_dict(),
    )

    orig_torch_save = torch.save
    dev_calls: list[int] = []

    def spy_dev(*args: object, **kwargs: object) -> Record:
        dev_calls.append(1)
        return evaluate_dev(*args, **kwargs)  # type: ignore[arg-type]

    def save_then_sigterm(obj: object, f: object) -> None:
        orig_torch_save(obj, f)  # type: ignore[arg-type]
        if isinstance(obj, dict) and obj.get("updates") == cfg.updates:
            os.kill(os.getpid(), signal.SIGTERM)

    mp.setattr(torch, "save", save_then_sigterm)
    mp.setattr(trainer_mod, "evaluate_dev", spy_dev)

    stopped = run_training(cfg)
    assert stopped["event"] == "interrupted"
    assert stopped["outcome"] == "signal-stop"
    assert stopped["updates"] == 2 and stopped["target_updates"] == 2
    assert "export" not in stopped
    assert not dev_calls
    assert not (out / "exports").exists()

    saved_res = read_json(out / "result.json")
    assert saved_res["event"] == "interrupted"
    assert saved_res["outcome"] == "signal-stop"
    assert not Path(str(saved_res["checkpoint"])).is_absolute()
    final_ckpt = resolve_ref(saved_res["checkpoint"], out)
    assert final_ckpt.is_file()

    # Equal-budget resume finishes pending final DEV + export without re-saving final_ckpt
    mp.setattr(torch, "save", orig_torch_save)
    save_calls: list[int] = []
    orig_save_ckpt = Trainer.save_checkpoint

    def spy_save_ckpt(self: Trainer, path: Path | None = None) -> Path:
        save_calls.append(self.updates)
        return orig_save_ckpt(self, path)

    mp.setattr(Trainer, "save_checkpoint", spy_save_ckpt)
    resumed = run_training(replace(cfg, mode="resume", parent=final_ckpt, updates=2))
    assert resumed["event"] == "complete"
    assert resumed["outcome"] == "budget-reached"
    assert save_calls == []
    assert len(dev_calls) == 1
    assert Path(str(record(resumed["export"])["path"])).is_file()


def test_wave3_area1_load_capture_verify_requires_pinned_sha256_refs(tmp_path: Path) -> None:
    import pytest

    from bitdraft.train.dataset import load_capture

    geom = tiny_geometry(layers=1)
    inputs = make_tiny_inputs(tmp_path / "inputs", geometry=geom, records=1)

    # 1. Tap-semantics capture with soft_targets, raw_capture, and fusion_measurement
    raw_manifest = read_json(inputs.corpus)
    row = copy.deepcopy(record(sequence(raw_manifest["records"])[0]))
    root = inputs.corpus.parent
    meta_path = resolve_ref(row["metadata"], root, verify=True)
    meta = read_json(meta_path)
    positions = [integer(x) for x in sequence(meta["logit_positions"])]
    greedy = [integer(x) for x in sequence(meta["greedy_ids"])]
    soft_path = meta_path.parent / "soft.bin"
    ids = np.asarray(greedy, dtype=np.int32)[:, None]
    lps = np.full((len(positions), 1), -0.1, dtype=np.float32)
    soft_path.write_bytes(
        np.concatenate([ids.view(np.uint8), lps.view(np.uint8)], axis=1).tobytes()
    )
    raw_cap_path = write_json(meta_path.parent / "capture.json", {"ok": True})
    meas_path = write_json(meta_path.parent / "fusion-measurement.json", {"ok": True})
    meta["soft_targets"] = {"file": "soft.bin", "k": 1, "positions": len(positions)}
    meta["raw_capture"] = file_ref(raw_cap_path, meta_path.parent)
    meta["fusion_measurement"] = file_ref(meas_path, meta_path.parent)
    pinned_meta_path = write_json(meta_path.with_name("pinned-metadata.json"), meta)
    row["metadata"] = file_ref(pinned_meta_path, root)
    row["files"] = [
        *sequence(row["files"]),
        file_ref(soft_path, root),
        file_ref(meas_path, root),
    ]

    # Pinned refs succeed with verify=True
    cap_ok = load_capture(row, root, hidden=geom.hidden, verify=True, load_soft=True)
    assert cap_ok.soft_ids is not None

    # Bare string or missing sha256 on metadata rejected
    for bad_meta in (str(pinned_meta_path), {"path": str(pinned_meta_path)}):
        bad_row = copy.deepcopy(row)
        bad_row["metadata"] = bad_meta
        with pytest.raises(ValueError, match="sha256"):
            load_capture(bad_row, root, hidden=geom.hidden, verify=True)

    # Bare string or missing sha256 on feature file in files rejected
    for bad_feat in (
        str(record(sequence(row["files"])[0])["path"]),
        {"path": str(record(sequence(row["files"])[0])["path"])},
    ):
        bad_row = copy.deepcopy(row)
        bad_files = list(sequence(bad_row["files"]))
        bad_files[0] = bad_feat
        bad_row["files"] = bad_files
        with pytest.raises(ValueError, match="sha256"):
            load_capture(bad_row, root, hidden=geom.hidden, verify=True)

    # Bare string or missing sha256 on soft.bin in files rejected (both load_soft=True and False)
    soft_idx = next(
        i
        for i, f in enumerate(sequence(row["files"]))
        if str(record(f)["path"]).endswith("soft.bin")
    )
    for bad_soft in (str(soft_path), {"path": str(soft_path)}):
        bad_row = copy.deepcopy(row)
        bad_files = list(sequence(bad_row["files"]))
        bad_files[soft_idx] = bad_soft
        bad_row["files"] = bad_files
        for ls in (True, False):
            with pytest.raises(ValueError, match="sha256"):
                load_capture(bad_row, root, hidden=geom.hidden, verify=True, load_soft=ls)

    # Bare string or missing sha256 on raw_capture / fusion_measurement in metadata rejected
    for key, target_file in (("raw_capture", raw_cap_path), ("fusion_measurement", meas_path)):
        for bad_ref in (target_file.name, {"path": target_file.name}):
            bad_meta_path = write_json(meta_path.parent / f"bad-{key}.json", meta | {key: bad_ref})
            bad_row = copy.deepcopy(row)
            bad_row["metadata"] = file_ref(bad_meta_path, root)
            with pytest.raises(ValueError, match="sha256"):
                load_capture(bad_row, root, hidden=geom.hidden, verify=True)

    # Unverified mode still accepts bare string paths
    unverified_row = copy.deepcopy(row)
    unverified_row["metadata"] = str(pinned_meta_path)
    unverified_row["files"] = [str(record(f)["path"]) for f in sequence(row["files"])]
    assert (
        load_capture(unverified_row, root, hidden=geom.hidden, verify=False).record_id == "train-0"
    )

    # 2. Fused-semantics capture: bare string or missing sha256 on fused.f16 rejected
    fused_res = fuse_corpus(
        inputs.corpus,
        inputs.baseline,
        tmp_path / "fused",
        dtype="f16",
        rows=8,
        device="cpu",
        geometry=geom,
    )
    fused_manifest_path = Path(str(record(fused_res["corpus"])["path"]))
    fused_root = fused_manifest_path.parent
    fused_row = copy.deepcopy(record(sequence(read_json(fused_manifest_path)["records"])[0]))
    assert load_capture(fused_row, fused_root, hidden=geom.hidden, verify=True).fused is True
    fused_file_ref = record(sequence(fused_row["files"])[0])
    for bad_fused in (str(fused_file_ref["path"]), {"path": str(fused_file_ref["path"])}):
        bad_fused_row = copy.deepcopy(fused_row)
        bad_files = list(sequence(bad_fused_row["files"]))
        bad_files[0] = bad_fused
        bad_fused_row["files"] = bad_files
        with pytest.raises(ValueError, match="sha256"):
            load_capture(bad_fused_row, fused_root, hidden=geom.hidden, verify=True)


def test_wave4_adam_moment_strides_shared_storage_and_restore_sanitization(tmp_path: Path) -> None:
    import pytest

    from bitdraft.train.diagnostics import evaluate_dev_checkpoint

    geom = tiny_geometry(layers=1, hidden=256, intermediate=256)
    inputs = make_tiny_inputs(tmp_path / "inputs", geometry=geom, records=1)
    cfg = replace(_cfg(tmp_path / "base", inputs), updates=4, geometry=geom.to_dict())
    model_init = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)

    with TrainingCorpus(
        inputs.corpus, seed=8101, grouping=cfg.grouping, shape=geom, slots=4
    ) as corpus:
        src = Trainer(copy.deepcopy(model_init), corpus, cfg)
        src.step()
        valid_ckpt = src.save_checkpoint()

        params = [p for values in model_init.parameter_groups().values() for p in values]
        sq_idx = next(i for i, p in enumerate(params) if p.ndim == 2 and p.shape[0] == p.shape[1])

        def _mutate_noncontig_exp_avg(st: dict[str, object]) -> None:
            moments = cast(
                dict[int, dict[str, torch.Tensor]],
                cast(dict[str, object], st["optimizer"])["state"],
            )
            moments[sq_idx]["exp_avg"] = moments[sq_idx]["exp_avg"].t()

        def _mutate_noncontig_exp_avg_sq(st: dict[str, object]) -> None:
            moments = cast(
                dict[int, dict[str, torch.Tensor]],
                cast(dict[str, object], st["optimizer"])["state"],
            )
            shape = moments[sq_idx]["exp_avg_sq"].shape
            moments[sq_idx]["exp_avg_sq"] = torch.zeros((1, shape[1]), dtype=torch.float32).expand(
                shape
            )

        def _mutate_shared_step(st: dict[str, object]) -> None:
            moments = cast(
                dict[int, dict[str, torch.Tensor]],
                cast(dict[str, object], st["optimizer"])["state"],
            )
            moments[1]["step"] = moments[0]["step"]

        def _mutate_shared_moment_same_param(st: dict[str, object]) -> None:
            moments = cast(
                dict[int, dict[str, torch.Tensor]],
                cast(dict[str, object], st["optimizer"])["state"],
            )
            moments[0]["exp_avg"].zero_()
            moments[0]["exp_avg_sq"] = moments[0]["exp_avg"]

        def _mutate_shared_backing_buffer(st: dict[str, object]) -> None:
            moments = cast(
                dict[int, dict[str, torch.Tensor]],
                cast(dict[str, object], st["optimizer"])["state"],
            )
            p0 = moments[0]["exp_avg"]
            p1 = moments[1]["exp_avg"]
            buf = torch.zeros(p0.numel() + p1.numel(), dtype=p0.dtype)
            moments[0]["exp_avg"] = buf[: p0.numel()].view_as(p0)
            moments[1]["exp_avg"] = buf[p0.numel() :].view_as(p1)

        faults = (
            ("noncontig_exp_avg", _mutate_noncontig_exp_avg),
            ("noncontig_exp_avg_sq", _mutate_noncontig_exp_avg_sq),
            ("shared_step", _mutate_shared_step),
            ("shared_moment_same_param", _mutate_shared_moment_same_param),
            ("shared_backing_buffer", _mutate_shared_backing_buffer),
        )
        restore_modes: tuple[Literal["resume", "continue", "branch"], ...] = (
            "resume",
            "continue",
            "branch",
        )
        for schema in ("checkpoint-v2", 3, 4, 5):
            for label, mutate in faults:
                state = cast(dict[str, object], torch.load(valid_ckpt, weights_only=True))
                state["schema"] = schema
                mutate(state)
                bad_ckpt = tmp_path / f"w4-adam-{schema}-{label}.pt"
                torch.save(state, bad_ckpt)
                for mode in restore_modes:
                    probe = copy.deepcopy(model_init)
                    t_probe = Trainer(probe, corpus, cfg)
                    ver = probe.output_norm._version
                    with pytest.raises(ValueError, match="checkpoint"):
                        t_probe.restore(bad_ckpt, mode=mode)
                    assert probe.output_norm._version == ver
                with pytest.raises(ValueError, match="checkpoint"):
                    evaluate_dev_checkpoint(cfg, inputs.dev_corpus, checkpoint=bad_ckpt)

        # Verify restored optimizer state across schemas 3, 4, 5, checkpoint-v2 has fresh
        # independent storage and contiguous parameter-matching strides before stepping.
        san_modes: tuple[Literal["resume", "continue"], ...] = ("resume", "continue")
        for schema in ("checkpoint-v2", 3, 4, 5):
            state = cast(dict[str, object], torch.load(valid_ckpt, weights_only=True))
            state["schema"] = schema
            ckpt_schema = tmp_path / f"w4-valid-{schema}.pt"
            torch.save(state, ckpt_schema)
            for san_mode in san_modes:
                restored = Trainer(copy.deepcopy(model_init), corpus, cfg)
                restored.restore(ckpt_schema, mode=san_mode)
                seen_ids: set[int] = set()
                seen_ptrs: set[int] = set()
                for param in restored.model.parameters():
                    entry = restored.optimizer.state[param]
                    for slot in ("step", "exp_avg", "exp_avg_sq"):
                        tensor = cast(torch.Tensor, entry[slot])
                        assert id(tensor) not in seen_ids
                        seen_ids.add(id(tensor))
                        ptr = int(tensor.untyped_storage().data_ptr())
                        assert ptr not in seen_ptrs
                        seen_ptrs.add(ptr)
                        assert tensor.is_contiguous()
                        if slot != "step":
                            assert tensor.stride() == param.stride()
                loss = restored.step()
                assert np.isfinite(loss)


def test_wave4_load_capture_verify_replay_provenance_and_measurement(tmp_path: Path) -> None:
    import pytest

    from bitdraft.data.protection import canonical_identity
    from bitdraft.io import string
    from bitdraft.train.dataset import load_capture

    geom = tiny_geometry(layers=1)
    inputs = make_tiny_inputs(tmp_path / "inputs", geometry=geom, records=1)

    fused_res = fuse_corpus(
        inputs.corpus,
        inputs.baseline,
        tmp_path / "fused",
        dtype="f16",
        rows=8,
        device="cpu",
        geometry=geom,
    )
    fused_manifest_path = Path(str(record(fused_res["corpus"])["path"]))
    fused_root = fused_manifest_path.parent
    base_row = copy.deepcopy(record(sequence(read_json(fused_manifest_path)["records"])[0]))
    base_meta_path = resolve_ref(base_row["metadata"], fused_root, verify=True)
    cell_dir = base_meta_path.parent
    base_meta = read_json(base_meta_path)
    tokens = [integer(t) for t in sequence(base_meta["input_tokens"])]
    tok_sha = canonical_identity({"tokens": tokens})

    # Legacy non-replay fused capture (with or without fusion-measurement.json in files) still
    # passes when valid, and rejects unpinned measurement.converted even if re-pinned in files.
    assert load_capture(base_row, fused_root, hidden=geom.hidden, verify=True).fused is True
    meas_path = cell_dir / "fusion-measurement.json"
    orig_meas_bytes = meas_path.read_bytes()
    orig_meas = read_json(meas_path)
    base_files = [
        f
        for f in sequence(base_row["files"])
        if resolve_ref(f, fused_root, verify=False).name
        not in {"token-stream.json", "fusion-measurement.json"}
    ]
    legacy_row_no_meas_ref: Record = dict(base_row) | {"files": list(base_files)}
    assert (
        load_capture(legacy_row_no_meas_ref, fused_root, hidden=geom.hidden, verify=True).fused
        is True
    )
    bad_conv_unpinned = {k: v for k, v in record(orig_meas["converted"]).items() if k != "sha256"}
    write_json(meas_path, orig_meas | {"converted": bad_conv_unpinned})
    with pytest.raises(ValueError, match="sha256"):
        load_capture(legacy_row_no_meas_ref, fused_root, hidden=geom.hidden, verify=True)
    repinned_bad_conv_row: Record = dict(base_row) | {
        "files": [*base_files, file_ref(meas_path, fused_root)]
    }
    with pytest.raises(ValueError, match="sha256"):
        load_capture(repinned_bad_conv_row, fused_root, hidden=geom.hidden, verify=True)
    meas_path.write_bytes(orig_meas_bytes)

    # Build a fully pinned fused replay capture with token_replay, token-stream.json, and fusion-measurement.json
    src_meta_path = write_json(cell_dir / "source-metadata.json", {"source": "ok"})
    ts_path = cell_dir / "token-stream.json"
    valid_ts: Record = {
        "schema": "token-stream-v1",
        "id": string(base_row["id"]),
        "tokens": tokens,
        "tokens_sha256": tok_sha,
        "prompt_tokens": integer(base_meta["prompt_tokens"]),
        "origin": {
            "route": "token-replay-v1",
            "source_metadata": file_ref(src_meta_path, cell_dir),
        },
    }
    write_json(ts_path, valid_ts)
    replay_meta: Record = dict(base_meta) | {
        "token_replay": {
            "source_metadata": file_ref(src_meta_path, cell_dir),
            "tokens_sha256": tok_sha,
        }
    }
    replay_meta_path = write_json(cell_dir / "replay-fused-metadata.json", replay_meta)
    replay_row: Record = dict(base_row) | {
        "metadata": file_ref(replay_meta_path, fused_root),
        "files": [
            *base_files,
            file_ref(ts_path, fused_root),
            file_ref(meas_path, fused_root),
        ],
    }

    # Valid pinned replay capture passes verify=True
    assert load_capture(replay_row, fused_root, hidden=geom.hidden, verify=True).fused is True

    # 1. Unpinned / missing / tampered token_replay.source_metadata rejected
    for label, bad_src_ref in (
        ("bare_string", src_meta_path.name),
        ("missing_sha", {"path": src_meta_path.name}),
        ("wrong_sha", file_ref(src_meta_path, cell_dir) | {"sha256": "0" * 64}),
        ("missing_key", None),
    ):
        tr = dict(record(replay_meta["token_replay"]))
        if bad_src_ref is None:
            tr.pop("source_metadata")
        else:
            tr["source_metadata"] = bad_src_ref
        bad_mp = write_json(cell_dir / f"bad-tr-{label}.json", replay_meta | {"token_replay": tr})
        bad_row = dict(replay_row) | {"metadata": file_ref(bad_mp, fused_root)}
        with pytest.raises(ValueError, match="sha256|source_metadata"):
            load_capture(bad_row, fused_root, hidden=geom.hidden, verify=True)

    # 2. Missing, unpinned, or corrupt token-stream.json rejected
    row_no_ts = dict(replay_row) | {"files": [*base_files, file_ref(meas_path, fused_root)]}
    with pytest.raises(ValueError, match="token-stream"):
        load_capture(row_no_ts, fused_root, hidden=geom.hidden, verify=True)

    for bad_ts_ref in (str(ts_path), {"path": str(ts_path.relative_to(fused_root))}):
        row_unpinned_ts = dict(replay_row) | {
            "files": [*base_files, bad_ts_ref, file_ref(meas_path, fused_root)]
        }
        with pytest.raises(ValueError, match="sha256"):
            load_capture(row_unpinned_ts, fused_root, hidden=geom.hidden, verify=True)

    altered_tokens = list(tokens)
    altered_tokens[0] += 1
    for bad_ts_body in (
        dict(valid_ts) | {"tokens": altered_tokens},
        dict(valid_ts) | {"tokens_sha256": "0" * 64},
        dict(valid_ts)
        | {
            "tokens": altered_tokens,
            "tokens_sha256": canonical_identity({"tokens": altered_tokens}),
        },
        dict(valid_ts)
        | {
            "origin": {
                "route": "token-replay-v1",
                "source_metadata": {"path": src_meta_path.name},
            }
        },
    ):
        write_json(ts_path, bad_ts_body)
        row_corrupt_ts = dict(replay_row) | {
            "files": [*base_files, file_ref(ts_path, fused_root), file_ref(meas_path, fused_root)]
        }
        with pytest.raises(ValueError, match="token-stream|sha256"):
            load_capture(row_corrupt_ts, fused_root, hidden=geom.hidden, verify=True)
    write_json(ts_path, valid_ts)

    # 3. Unpinned sidecar fusion-measurement.json or unpinned/corrupt converted ref rejected
    row_no_meas = dict(replay_row) | {"files": [*base_files, file_ref(ts_path, fused_root)]}
    with pytest.raises(ValueError, match="fusion-measurement"):
        load_capture(row_no_meas, fused_root, hidden=geom.hidden, verify=True)

    for bad_conv in (
        string(record(orig_meas["converted"])["path"]),
        bad_conv_unpinned,
        record(orig_meas["converted"]) | {"sha256": "0" * 64},
        file_ref(src_meta_path, cell_dir),
    ):
        write_json(meas_path, orig_meas | {"converted": bad_conv})
        row_bad_meas = dict(replay_row) | {
            "files": [*base_files, file_ref(ts_path, fused_root), file_ref(meas_path, fused_root)]
        }
        with pytest.raises(ValueError, match="sha256|converted"):
            load_capture(row_bad_meas, fused_root, hidden=geom.hidden, verify=True)
    meas_path.write_bytes(orig_meas_bytes)

    # 4. Wave 5: deleting BOTH fusion-measurement.json on disk AND its ref MUST fail for fused replay
    # (while pinned entry/metadata measurement ref still passes, and legacy non-replay fused still passes)
    alt_meas_path = cell_dir / "pinned-measurement.json"
    alt_meas_path.write_bytes(orig_meas_bytes)
    meas_path.unlink()
    row_deleted_both = dict(replay_row) | {"files": [*base_files, file_ref(ts_path, fused_root)]}
    with pytest.raises(ValueError, match="fusion-measurement"):
        load_capture(row_deleted_both, fused_root, hidden=geom.hidden, verify=True)

    # Legacy non-replay fused capture without sidecar file or reference still passes
    assert (
        load_capture(legacy_row_no_meas_ref, fused_root, hidden=geom.hidden, verify=True).fused
        is True
    )

    # Pinned fusion_measurement in entry or metadata satisfies the fused replay requirement
    row_entry_meas = dict(row_deleted_both) | {
        "fusion_measurement": file_ref(alt_meas_path, fused_root)
    }
    assert load_capture(row_entry_meas, fused_root, hidden=geom.hidden, verify=True).fused is True

    replay_meta_with_meas = dict(replay_meta) | {
        "fusion_measurement": file_ref(alt_meas_path, cell_dir)
    }
    mp_with_meas = write_json(cell_dir / "replay-fused-meta-meas.json", replay_meta_with_meas)
    row_meta_meas = dict(row_deleted_both) | {"metadata": file_ref(mp_with_meas, fused_root)}
    assert load_capture(row_meta_meas, fused_root, hidden=geom.hidden, verify=True).fused is True

    # Tampering alt_meas_path fails digest verification for both entry and metadata refs
    alt_meas_path.write_bytes(canonical_json(orig_meas | {"relative_l2": 99.0}))
    with pytest.raises(ValueError, match="size mismatch|sha256 mismatch"):
        load_capture(row_entry_meas, fused_root, hidden=geom.hidden, verify=True)
    with pytest.raises(ValueError, match="size mismatch|sha256 mismatch"):
        load_capture(row_meta_meas, fused_root, hidden=geom.hidden, verify=True)
    alt_meas_path.unlink()
    meas_path.write_bytes(orig_meas_bytes)


def test_col_gptq_calibration_woodbury_parity_outlier_recovery_and_guarded_resume(
    tmp_path: Path,
) -> None:
    import gguf
    import pytest

    from bitdraft.model.calibration import _gptq_hinv_upper

    # 1. Woodbury (n < k) matches direct Cholesky inverse to tight tolerance.
    gen = torch.Generator().manual_seed(41)
    x_rect = torch.randn((12, 32), generator=gen)
    hinv_w, perm_w, invperm_w, d_w = _gptq_hinv_upper(x_rect, damp=0.25)
    xp = x_rect[:, perm_w].double()
    h_ref = (xp.t() @ xp) / float(x_rect.shape[0])
    h_ref.diagonal().add_(0.25 * float(d_w.mean()))
    hinv_ref = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(h_ref)), upper=True
    ).float()
    assert torch.allclose(hinv_w, hinv_ref, atol=1e-4, rtol=1e-4)
    assert torch.equal(perm_w[invperm_w], torch.arange(32))

    # 2. Outlier-channel oracle: A8 + col_gptq slashes FFN error vs A4 + reference.
    geom = tiny_geometry(layers=2)
    inputs = make_tiny_inputs(tmp_path, geometry=geom, records=2)
    with TrainingCorpus(inputs.corpus, seed=8101, shape=geom, slots=4) as corpus:
        m_ref = load_w1m(
            inputs.source,
            inputs.baseline,
            inputs.vocabulary,
            geometry=geom,
            latent_multiple=None,
            gate_up_bits=4,
        )
        # Inject Qwen-like systematic channel-0/3 outlier structure (large x, small W col).
        with torch.no_grad():
            for blk in m_ref.blocks:
                assert isinstance(blk, Layer)
                blk.ffn_norm[0] = 35.0
                blk.ffn_norm[3] = -35.0
                assert isinstance(blk.gate, Projection) and isinstance(blk.up, Projection)
                blk.gate.latent_sign[:, [0, 3]] *= 0.2
                blk.up.latent_sign[:, [0, 3]] *= 0.2
        m_bf16 = copy.deepcopy(m_ref)
        m_cand = load_w1m(
            inputs.source,
            inputs.baseline,
            inputs.vocabulary,
            geometry=geom,
            latent_multiple=None,
            gate_up_bits=8,
        )
        with torch.no_grad():
            for src_p, dst_p in zip(m_bf16.parameters(), m_cand.parameters(), strict=True):
                dst_p.copy_(src_p)
        m_cand_dev = copy.deepcopy(m_cand)

        sample = Sample(2, 2, 13)
        policy = BinaryCalibration(mode="col_gptq", damp_gate_up=0.25, damp_down=0.50)
        cal_ref = calibrate(m_ref, corpus, sample=sample, slots=4)
        cal_cand = calibrate(m_cand, corpus, sample=sample, slots=4, policy=policy)
        cal_dev = calibrate(
            m_cand_dev, corpus, sample=sample, slots=4, device_search=True, policy=policy
        )
        assert cal_cand["mode"] == "col_gptq"
        assert cal_cand["values_sha256"] == cal_dev["values_sha256"]
        assert record(cal_cand["fitted"])["gain"] == "column_abs_ratio"
        assert record(cal_cand["fitted"])["signs"] == "hessian_gptq"
        assert record(cal_ref["fitted"])["gain"] is False

        # Column gains for outlier channels 0 and 3 must drop well below 1.0.
        g0 = m_cand.named_projections()[0][1].log_gain.detach().exp()
        assert float(g0[0]) < 0.5 and float(g0[3]) < 0.5

        # bound_latents must preserve 100% of GPTQ signs without raising.
        signs_before = [p.latent_sign.detach().ge(0).clone() for _, p in m_cand.named_projections()]
        bound_latents(m_cand, 3.0)
        for (_, proj), s_before in zip(m_cand.named_projections(), signs_before, strict=True):
            assert torch.equal(proj.latent_sign.detach().ge(0), s_before)
            assert float(proj.latent_sign.detach().abs().max()) <= 1.0

        # Compare hidden-state reconstruction against exact BF16 FFN on all corpus sequences.
        def exact_bf16_hidden(
            model_src: object, cap: Capture, anchors: tuple[int, ...]
        ) -> torch.Tensor:
            from bitdraft.model.w1m import W1M

            assert isinstance(model_src, W1M)
            # Temporarily evaluate exact FFN weights via FeedForwardTable-like forward.
            plain_t = {
                "fc.weight": model_src.fusion.operand,
                "enc.output_norm.weight": model_src.encoder_norm,
                "output_norm.weight": model_src.output_norm,
            }
            for i, blk in enumerate(model_src.blocks):
                assert isinstance(blk, Layer)
                assert isinstance(blk.gate, Projection)
                assert isinstance(blk.up, Projection)
                assert isinstance(blk.down, Projection)
                plain_t[f"blk.{i}.attn_norm.weight"] = blk.attn_norm
                plain_t[f"blk.{i}.attn_q_norm.weight"] = blk.q_norm
                plain_t[f"blk.{i}.attn_k_norm.weight"] = blk.k_norm
                plain_t[f"blk.{i}.ffn_norm.weight"] = blk.ffn_norm
                plain_t[f"blk.{i}.attn_q.weight"] = blk.query.operand
                plain_t[f"blk.{i}.attn_k.weight"] = blk.key.operand
                plain_t[f"blk.{i}.attn_v.weight"] = blk.value.operand
                plain_t[f"blk.{i}.attn_output.weight"] = blk.output.operand
                plain_t[f"blk.{i}.ffn_gate.weight"] = blk.gate.latent_sign
                plain_t[f"blk.{i}.ffn_up.weight"] = blk.up.latent_sign
                plain_t[f"blk.{i}.ffn_down.weight"] = blk.down.latent_sign
            plain_m = W1M(
                plain_t, model_src.vocabulary, model_src.mask, model_src.geometry, plain=True
            )
            return plain_m.group_hidden(cap.features, cap.tokens, anchors, 4, cap.fused)

        with torch.no_grad():
            cap, windows, _ = corpus.sample(0)
            anchors = tuple(w.anchor for w in windows[:4])
            h_exact = exact_bf16_hidden(m_bf16, cap, anchors)
            h_ref = m_ref.group_hidden(cap.features, cap.tokens, anchors, 4, cap.fused)
            h_cand = m_cand.group_hidden(cap.features, cap.tokens, anchors, 4, cap.fused)
            err_ref = float((h_ref - h_exact).square().sum())
            err_cand = float((h_cand - h_exact).square().sum())
            assert err_cand < 0.4 * err_ref, (
                f"expected >60% MSE drop: cand={err_cand} ref={err_ref}"
            )

    # 3. Full run_training -> guarded updates -> checkpoint -> exact resume -> w1ax-v2 export seam!
    cfg_a8 = TrainConfig(
        source=inputs.source,
        baseline=inputs.baseline,
        vocabulary=inputs.vocabulary,
        corpus=inputs.corpus,
        output=tmp_path / "run-a8-gptq",
        device="cpu",
        seed=8101,
        updates=3,
        slots=4,
        grouping=Grouping(max_windows=8, activation_bytes=1024**3, device_bytes=2 * 1024**3),
        optimization=Optimization(
            step_sizes=default_step_sizes(),
            schedule=Schedule(decay="cosine", warmup_updates=1, start_update=0, final_update=5),
            latent_multiple=3.0,
        ),
        calibration=Sample(2, 2, 13),
        calibration_policy=BinaryCalibration(mode="col_gptq", passes_gate_up=2, passes_down=1),
        gate_up_bits=8,
        binary_update="guarded",
        checkpoint_every=0,
        log_every=1,
        telemetry=True,
        geometry=geom.to_dict(),
    )
    res1 = run_training(cfg_a8)
    assert record(res1["binary_counts"])["adam"] == 3
    cal_disk = read_json(cfg_a8.output / "calibration.json")
    assert cal_disk["mode"] == "col_gptq"
    exp_path = Path(str(record(res1["export"])["path"]))
    reader = gguf.GGUFReader(str(exp_path))
    assert reader.fields["blk.0.ffn_gate.w1ax.bits"].contents() == 8
    assert reader.fields["blk.0.ffn_up.w1ax.bits"].contents() == 8
    assert reader.fields["blk.0.ffn_down.w1ax.bits"].contents() == 8

    # Exact resume from step 3 to step 5 must match an uninterrupted 5-step run byte-for-byte.
    ckpt_3 = Path(str(res1["checkpoint"]))
    cfg_resume = replace(
        cfg_a8,
        output=tmp_path / "run-a8-resume",
        mode="resume",
        parent=ckpt_3,
        updates=5,
    )
    res_resume = run_training(cfg_resume)
    cfg_full = replace(cfg_a8, output=tmp_path / "run-a8-full", updates=5)
    res_full = run_training(cfg_full)
    assert record(res_resume["export"])["sha256"] == record(res_full["export"])["sha256"]

    # Refusal: restoring an 8-bit checkpoint into a 4-bit model must fail closed!
    with TrainingCorpus(inputs.corpus, seed=8101, shape=geom, slots=4) as corpus:
        m_a4 = load_w1m(
            inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom, gate_up_bits=4
        )
        t_a4 = Trainer(m_a4, corpus, replace(cfg_a8, gate_up_bits=4, calibration_policy=None))
        with pytest.raises(ValueError, match="gate_up_bits"):
            t_a4.restore(ckpt_3, mode="continue")

    # 4. Midpoint-off, local-target (match_source_path=False), and recompute/reference parity.
    cfg_recomp = replace(cfg_a8, output=tmp_path / "run-a8-recomp", binary_update="recompute")
    cfg_ref_upd = replace(cfg_a8, output=tmp_path / "run-a8-refupd", binary_update="reference")
    res_recomp = run_training(cfg_recomp)
    res_ref_upd = run_training(cfg_ref_upd)
    assert res_recomp["last_loss"] == res1["last_loss"] == res_ref_upd["last_loss"]
    r_guard = gguf.GGUFReader(str(record(res1["export"])["path"]))
    for other_res in (res_recomp, res_ref_upd):
        r_other = gguf.GGUFReader(str(record(other_res["export"])["path"]))
        assert len(r_guard.tensors) == len(r_other.tensors)
        for t_a, t_b in zip(r_guard.tensors, r_other.tensors, strict=True):
            assert t_a.name == t_b.name and np.array_equal(t_a.data, t_b.data)

    cfg_nomid = replace(
        cfg_a8,
        output=tmp_path / "run-a8-nomid",
        updates=2,
        features=Features(midpoint="off"),
        calibration_policy=BinaryCalibration(
            mode="col_gptq", passes_gate_up=2, passes_down=1, match_source_path=False
        ),
    )
    res_nomid = run_training(cfg_nomid)
    cal_nomid = read_json(cfg_nomid.output / "calibration.json")
    assert record(cal_nomid["fitted"])["midpoint"] is False
    for table in record(cal_nomid["tables"]).values():
        assert float(str(record(table)["mean_abs_midpoint"])) == 0.0
    assert record(res_nomid["binary_counts"])["adam"] == 2
