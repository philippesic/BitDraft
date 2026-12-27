import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from bitdraft.config import (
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
    read_json,
    record,
    sequence,
)
from bitdraft.model.calibration import TRUST_MULTIPLE, calibrate, choose_bound, fit_rows
from bitdraft.model.w1m import Projection, bound_latents, clamp_latents, feature_parameters
from bitdraft.model.weights import load_fc, load_w1m
from bitdraft.train.dataset import CaptureCache, TrainingCorpus
from bitdraft.train.diagnostics import evaluate_dev, replay_agreement
from bitdraft.train.fusing import fuse_corpus
from bitdraft.train.trainer import Trainer
from tests.numerical.fixtures import make_tiny_inputs, tiny_geometry


def _trainer_config(
    inputs_dir: Path,
    source: Path,
    baseline: Path,
    vocabulary: Path,
    corpus: Path,
    *,
    slots: int = 4,
    updates: int = 6,
    schedule: Schedule | None = None,
    features: Features | None = None,
    telemetry: bool = False,
    logical_windows: int | None = None,
) -> TrainConfig:
    return TrainConfig(
        source=source,
        baseline=baseline,
        vocabulary=vocabulary,
        corpus=corpus,
        output=inputs_dir,
        device="cpu",
        seed=8101,
        updates=updates,
        slots=slots,
        grouping=Grouping(
            max_windows=8,
            activation_bytes=1024**3,
            device_bytes=2 * 1024**3,
            logical_windows=logical_windows,
        ),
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
        w = torch.randn((8, 16), generator=gen, dtype=torch.float32) * 0.2
        proj = Projection(
            w, 4, torch.nn.Parameter(torch.zeros(16)), torch.nn.Parameter(torch.tensor(0.0))
        )
        massive = [torch.randn((6, 16), generator=gen, dtype=torch.float32) * 40.0]
        bound = choose_bound(proj, massive, w)
        self.assertGreater(bound, 5.0)
        with torch.no_grad():
            proj.log_clip.fill_(float(torch.tensor(bound).log().item()))
        fitted = fit_rows(proj, massive, w, fit_midpoint=True)
        self.assertIsNotNone(fitted["relative_residual"])
        self.assertLess(float(str(fitted["relative_residual"])), 0.7)

        clamp_w = torch.ones((4, 8), dtype=torch.float32) * 0.01
        clamp_proj = Projection(
            clamp_w, 4, torch.nn.Parameter(torch.zeros(8)), torch.nn.Parameter(torch.tensor(0.0))
        )
        initial_scale = clamp_proj.scale.detach().clone()
        x_small = [torch.randn((16, 8), generator=gen, dtype=torch.float32) * 0.5]
        huge_target = torch.ones((4, 8), dtype=torch.float32) * (TRUST_MULTIPLE * 10.0)
        clamped = fit_rows(clamp_proj, x_small, huge_target, fit_midpoint=False)
        self.assertEqual(clamped["kept_initial_scale_rows"], 4)
        self.assertTrue(torch.equal(clamp_proj.scale.detach(), initial_scale))

        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=2)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=2)
            with TrainingCorpus(inputs.corpus, seed=8101, shape=geom, slots=4) as corpus:
                model_a = load_w1m(
                    inputs.source,
                    inputs.baseline,
                    inputs.vocabulary,
                    geometry=geom,
                    latent_multiple=None,
                )
                model_b = load_w1m(
                    inputs.source,
                    inputs.baseline,
                    inputs.vocabulary,
                    geometry=geom,
                    latent_multiple=None,
                )
                rec_a = calibrate(model_a, corpus, sample=Sample(2, 2, 7), slots=4)
                rec_b = calibrate(model_b, corpus, sample=Sample(2, 2, 7), slots=4)
                self.assertEqual(rec_a["values_sha256"], rec_b["values_sha256"])

                no_mid = load_w1m(
                    inputs.source,
                    inputs.baseline,
                    inputs.vocabulary,
                    geometry=geom,
                    features=Features(midpoint="off"),
                    latent_multiple=None,
                )
                calibrate(no_mid, corpus, sample=Sample(2, 2, 7), slots=4)
                for p in feature_parameters(no_mid, "midpoint"):
                    self.assertTrue(torch.equal(p.detach(), torch.zeros_like(p)))

    def test_feature_switches_exclude_and_fix_params(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=1)
            cases: tuple[tuple[str, Features], ...] = (
                ("scale", Features(scale="fixed")),
                ("clip", Features(clip="fixed")),
                ("gain", Features(gain="off")),
                ("midpoint", Features(midpoint="off")),
            )
            for name, feat in cases:
                model = load_w1m(
                    inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom, features=feat
                )
                self.assertNotIn(name, model.parameter_groups())
                before = [p.detach().clone() for p in feature_parameters(model, name)]
                cfg = _trainer_config(
                    Path(tmp) / f"run-{name}",
                    inputs.source,
                    inputs.baseline,
                    inputs.vocabulary,
                    inputs.corpus,
                    features=feat,
                )
                with TrainingCorpus(inputs.corpus, seed=8101, shape=geom, slots=4) as corpus:
                    trainer = Trainer(model, corpus, cfg)
                    trainer.step()
                after = [p.detach() for p in feature_parameters(model, name)]
                for b, a in zip(before, after, strict=True):
                    self.assertTrue(torch.equal(b, a), name)
                    if name in feat.off:
                        self.assertTrue(torch.equal(a, torch.zeros_like(a)))

    def test_bound_and_clamp_latents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=2)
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
            tokens = (1, 2, 3, 4, 5, 6, 7, 8)
            before_out = model.forward(feats, tokens, anchor=2, slots=4).detach().clone()
            before_signs = [
                (p.latent_sign.detach() >= 0).clone() for _, p in model.named_projections()
            ]
            bound_latents(model, 3.0)
            after_out = model.forward(feats, tokens, anchor=2, slots=4).detach()
            self.assertTrue(torch.equal(before_out, after_out))
            for prev_sign, (_, proj) in zip(before_signs, model.named_projections(), strict=True):
                self.assertTrue(torch.equal(proj.latent_sign.detach() >= 0, prev_sign))
                self.assertLessEqual(float(proj.latent_sign.detach().abs().max().item()), 1.0)
            with torch.no_grad():
                for _, proj in model.named_projections():
                    proj.latent_sign.mul_(4.0)
            clamp_latents(model)
            for _, proj in model.named_projections():
                self.assertLessEqual(float(proj.latent_sign.detach().abs().max().item()), 1.0)


class TestTrainerAndPrefetch(unittest.TestCase):
    def test_trainer_piece_accumulation_cosine_and_nonfinite_abort(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=1)
            sched = Schedule(decay="cosine", warmup_updates=2, start_update=0, final_update=6)
            cfg_single = _trainer_config(
                Path(tmp) / "single",
                inputs.source,
                inputs.baseline,
                inputs.vocabulary,
                inputs.corpus,
                schedule=sched,
                telemetry=False,
            )
            cfg_telem = _trainer_config(
                Path(tmp) / "telem",
                inputs.source,
                inputs.baseline,
                inputs.vocabulary,
                inputs.corpus,
                schedule=sched,
                telemetry=True,
            )
            with TrainingCorpus(inputs.corpus, seed=8101, shape=geom, slots=4) as corpus:
                m1 = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)
                m2 = copy.deepcopy(m1)
                m3 = copy.deepcopy(m1)
                t1 = Trainer(m1, corpus, cfg_single)
                t2 = Trainer(m2, corpus, cfg_single)
                t3 = Trainer(m3, corpus, cfg_telem)
                capture, windows, _ = corpus.sample(0)
                chosen = windows[:3]
                loss_full = t1.update(capture, chosen, slots=4, piece_limit=None)
                loss_pieces = t2.update(capture, chosen, slots=4, piece_limit=1)
                loss_telem = t3.update(capture, chosen, slots=4, piece_limit=None)
                self.assertAlmostEqual(loss_full, loss_pieces, places=4)
                self.assertEqual(loss_full, loss_telem)
                self.assertEqual(t2.pieces, 3)
                self.assertEqual(t2.split_steps, 1)
                for p1, p2, p3 in zip(
                    m1.parameters(), m2.parameters(), m3.parameters(), strict=True
                ):
                    self.assertTrue(torch.allclose(p1.detach(), p2.detach(), atol=1e-5))
                    self.assertTrue(torch.equal(p1.detach(), p3.detach()))
                expected_lr = default_step_sizes()["sign"] * sched.multiplier(0)
                sign_group = next(g for g in t1.optimizer.param_groups if g["name"] == "sign")
                self.assertAlmostEqual(float(sign_group["lr"]), expected_lr, places=10)
                assert t3.telemetry is not None
                snap = t3.telemetry.snapshot(t3.updates, t3.clocks)
                self.assertIsNotNone(snap)
                assert snap is not None
                self.assertIn("gradient_norms", snap)
                self.assertIn("signs", snap)

                before_abort = [p.detach().clone() for p in m1.parameters()]
                bad_feats = capture.features.clone()
                bad_feats[0, 0] = float("nan")
                bad_cap = type(capture)(
                    capture.record_id, capture.tokens, bad_feats, capture.windows, capture.fused
                )
                with self.assertRaises((ValueError, RuntimeError)):
                    t1.update(bad_cap, chosen, slots=4)
                for prev, cur in zip(before_abort, m1.parameters(), strict=True):
                    self.assertTrue(torch.equal(prev, cur.detach()))

    def test_checkpoint_resume_continue_and_branch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=2)
            cfg = _trainer_config(
                Path(tmp) / "base",
                inputs.source,
                inputs.baseline,
                inputs.vocabulary,
                inputs.corpus,
                updates=4,
            )
            with TrainingCorpus(inputs.corpus, seed=8101, shape=geom, slots=4) as corpus:
                torch.manual_seed(101)
                m_ref = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)
                t_ref = Trainer(m_ref, corpus, cfg)
                t_ref.step()
                t_ref.step()
                ckpt = t_ref.save_checkpoint()
                loss3 = t_ref.step()
                loss4 = t_ref.step()
                ref_params = [p.detach().clone() for p in m_ref.parameters()]

                m_res = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)
                t_res = Trainer(m_res, corpus, cfg)
                t_res.restore(ckpt, mode="resume")
                self.assertEqual(t_res.step(), loss3)
                self.assertEqual(t_res.step(), loss4)
                for p_ref, p_res in zip(ref_params, m_res.parameters(), strict=True):
                    self.assertTrue(torch.equal(p_ref, p_res.detach()))

                cfg_diff = _trainer_config(
                    Path(tmp) / "diff",
                    inputs.source,
                    inputs.baseline,
                    inputs.vocabulary,
                    inputs.corpus,
                    slots=8,
                )
                t_bad = Trainer(
                    load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom),
                    corpus,
                    cfg_diff,
                )
                with self.assertRaises(ValueError):
                    t_bad.restore(ckpt, mode="resume")

                m_cont = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)
                t_cont = Trainer(m_cont, corpus, cfg)
                t_cont.restore(ckpt, mode="continue")
                self.assertEqual(t_cont.updates, 2)
                self.assertEqual(t_cont.cursor, 0)
                self.assertEqual(len(t_cont.lineage), 1)
                self.assertTrue(bool(t_cont.optimizer.state))

                m_br = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)
                t_br = Trainer(m_br, corpus, cfg)
                t_br.restore(ckpt, mode="branch")
                self.assertEqual(t_br.updates, 0)
                self.assertEqual(t_br.cursor, 0)
                self.assertEqual(len(t_br.lineage), 1)
                self.assertFalse(bool(t_br.optimizer.state))

    def test_capture_cache_prefetch_and_fuse_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=2)
            with (
                TrainingCorpus(inputs.corpus, seed=8101, shape=geom, slots=4) as corpus,
                CaptureCache(hidden=geom.hidden, max_entries=1) as pref_cache,
            ):
                row0, row1 = corpus.rows[0], corpus.rows[1]
                sync0 = pref_cache.load(row0.entry, row0.root)
                sync1 = pref_cache.load(row1.entry, row1.root)
                pref_cache.prefetch(row0.cache_key, row0.entry, row0.root)
                got0 = pref_cache.get(row0.cache_key, row0.entry, row0.root)
                pref_cache.prefetch(row1.cache_key, row1.entry, row1.root)
                got1 = pref_cache.get(row1.cache_key, row1.entry, row1.root)
                self.assertTrue(torch.equal(sync0.features, got0.features))
                self.assertTrue(torch.equal(sync1.features, got1.features))
                self.assertEqual(sync0.windows, got0.windows)

            fused_dir = Path(tmp) / "fused"
            result = fuse_corpus(
                inputs.corpus,
                inputs.baseline,
                fused_dir,
                dtype="f16",
                rows=8,
                device="cpu",
                geometry=geom,
            )
            self.assertEqual(result["status"], "converted")
            fused_manifest = Path(str(record(result["corpus"])["path"]))
            fc_operand, _ = load_fc(inputs.baseline, geometry=geom)
            with (
                TrainingCorpus(inputs.corpus, seed=8101, shape=geom, slots=4) as raw_corpus,
                TrainingCorpus(fused_manifest, seed=8101, shape=geom, slots=4) as fused_corpus,
            ):
                raw_cap = raw_corpus.load(0)
                fused_cap = fused_corpus.load(0)
                expected_chunks = torch.cat(
                    [
                        torch.nn.functional.linear(
                            raw_cap.features[start : start + 8].float(), fc_operand
                        ).half()
                        for start in range(0, raw_cap.features.shape[0], 8)
                    ],
                    dim=0,
                )
                self.assertTrue(torch.equal(fused_cap.features, expected_chunks))
                expected_full = torch.nn.functional.linear(
                    raw_cap.features.float(), fc_operand
                ).half()
                self.assertTrue(
                    torch.allclose(fused_cap.features.float(), expected_full.float(), atol=1e-3)
                )
                model = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)
                cfg = _trainer_config(
                    Path(tmp) / "fused-run",
                    inputs.source,
                    inputs.baseline,
                    inputs.vocabulary,
                    fused_manifest,
                )
                trainer = Trainer(model, fused_corpus, cfg)
                loss = trainer.step()
                self.assertGreater(loss, 0.0)

            f16_inputs = make_tiny_inputs(
                Path(tmp) / "f16-src", geometry=geom, records=1, feature_dtype="float16"
            )
            with TrainingCorpus(f16_inputs.corpus, seed=8101, shape=geom, slots=4) as f16_corpus:
                f16_cap = f16_corpus.load(0)
                self.assertEqual(f16_cap.features.dtype, torch.float16)

    def test_evaluate_dev_and_replay_agreement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=1)
            model = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)
            rng_before = torch.get_rng_state()
            dev_res = evaluate_dev(model, inputs.dev_corpus, slots=4, device="cpu")
            self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
            self.assertGreater(int(str(dev_res["windows"])), 0)
            self.assertIn("code", record(dev_res["by_category"]))

            ref_manifest = read_json(inputs.corpus)
            ref_row = record(sequence(ref_manifest["records"])[0])
            ref_meta_path = Path(str(record(ref_row["metadata"])["path"]))
            ref_meta = read_json(ref_meta_path)
            tokens_sha = canonical_json({"tokens": ref_meta["input_tokens"]})[:-1]
            import hashlib

            t_digest = hashlib.sha256(tokens_sha).hexdigest()

            def make_replay(name: str, drift: float, alter_token: bool) -> Path:
                rdir = Path(tmp) / name
                cell = rdir / "train-0"
                cell.mkdir(parents=True)
                files: list[Record] = []
                for item in sequence(ref_row["files"]):
                    src = Path(str(record(item)["path"]))
                    dst = cell / src.name
                    if drift != 0.0 and src.name == "layer-2.f32":
                        arr = np.frombuffer(src.read_bytes(), dtype=np.float32).copy()
                        arr[0] += np.float32(drift)
                        atomic_write_bytes(dst, arr.tobytes())
                    else:
                        atomic_write_bytes(dst, src.read_bytes())
                    files.append(file_ref(dst))
                rep_tokens = list(sequence(ref_meta["input_tokens"]))
                if alter_token:
                    rep_tokens[0] = int(str(rep_tokens[0])) + 1
                stream_path = cell / "token-stream.json"
                atomic_write_bytes(stream_path, canonical_json({"tokens_sha256": t_digest}))
                files.append(file_ref(stream_path))
                rep_meta = dict(ref_meta) | {
                    "input_tokens": rep_tokens,
                    "token_replay": {
                        "source_metadata": file_ref(ref_meta_path),
                        "tokens_sha256": t_digest,
                    },
                }
                rep_meta_path = cell / "training-metadata.json"
                atomic_write_bytes(rep_meta_path, canonical_json(rep_meta))
                rep_row = dict(ref_row) | {"metadata": file_ref(rep_meta_path), "files": files}
                out_manifest = rdir / "corpus.json"
                atomic_write_bytes(
                    out_manifest, canonical_json(dict(ref_manifest) | {"records": [rep_row]})
                )
                return out_manifest

            same = replay_agreement(
                inputs.corpus, make_replay("rep-same", 0.0, False), hidden=geom.hidden
            )
            self.assertEqual(same["decision"], "bit-identical")
            self.assertTrue(same["bit_identical"])

            drifted = replay_agreement(
                inputs.corpus, make_replay("rep-drift", 0.05, False), hidden=geom.hidden
            )
            self.assertEqual(
                drifted["decision"], "values differ: matched training and serving check required"
            )
            self.assertFalse(drifted["bit_identical"])

            retok = replay_agreement(
                inputs.corpus, make_replay("rep-retok", 0.0, True), hidden=geom.hidden
            )
            self.assertEqual(retok["decision"], "refused: identities or labels")
            self.assertFalse(retok["identities_exact"])
