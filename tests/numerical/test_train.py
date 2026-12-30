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

import numpy as np
import torch

from bitdraft.config import (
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
from bitdraft.model.w1m import Projection, bound_latents, clamp_latents, feature_parameters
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
                parse(binary_update="guarded", plain=True)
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
