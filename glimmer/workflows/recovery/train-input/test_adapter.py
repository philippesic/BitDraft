from __future__ import annotations

import fcntl
import hashlib
import json
import os
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from glimmer_writer import codec
from safetensors.torch import load_file, save_file
from sealed_input import ASSISTANT, PINS, SYNTH1, SealedRun
from train_input import FusionBinding, Policy, TrainingCorpus, int8_roundtrip
from trainer.dflash2_model import DFlash2Control, DFlash2Geometry, dflash2_shapes
from trainer.dflash2_trainer import DFlash2TrainConfig

from bitdraft.data.protection import canonical_identity
from bitdraft.io import canonical_json, file_ref, read_json, sha256_file
from bitdraft.model.w1m import bound_latents

HERE = Path(__file__).resolve().parent
WIDTH = 32
VOCAB = 202048


def tiny_model():
    cfg = replace(
        DFlash2Geometry.tiny_synthetic(
            layers=1,
            hidden=WIDTH,
            intermediate=64,
            heads=2,
            kv_heads=1,
            head_dim=16,
            slots=16,
            conv_group_size=8,
            selector_rank=0,
            selector_top_k=0,
            window=2048,
        ),
        logit_scale=0.0,
        final_logit_softcapping=0.0,
    )
    gen = torch.Generator().manual_seed(216)
    weights = {}
    for name, shape in dflash2_shapes(cfg, VOCAB).items():
        x = torch.ones(shape) if len(shape) == 1 else torch.randn(shape, generator=gen) * 0.07
        if name.endswith("conv_base"):
            x[:, 0, :] += 1
        weights[name] = x
    emb, head = (torch.randn(VOCAB, WIDTH, generator=gen).mul_(0.11) for _ in range(2))
    model = DFlash2Control(weights, emb, head, mask=201818, geometry=cfg)
    bound_latents(model, 3.0)
    return model


@torch.no_grad()
def independent_loss(model, capture, windows):
    losses = []
    for window in windows:
        a = window.anchor
        x = capture.features[: a + 1].clone()
        x[a].fill_(123)
        hidden = model.group_hidden(x, capture.tokens[: a + 1], (a,), slots=16)[0]
        target = torch.tensor(capture.tokens[a + 1 : a + 16])
        scores = hidden[1 : 1 + len(target)] @ model.lm_head.T
        ce = scores.logsumexp(-1) - scores[torch.arange(len(target)), target]
        weights = torch.exp(-torch.arange(len(target)).float() / 7)
        losses.append((ce * weights).sum() / weights.sum())
    return torch.stack(losses).mean().item()


def fixture(name):
    return SealedRun.open(SYNTH1 / name, PINS[name])


def trainer_state(trainer):
    h = hashlib.sha256()
    for param in trainer.model.parameters():
        h.update(param.detach().numpy())
        for name, value in sorted(trainer.optimizer.state[param].items()):
            h.update(name.encode())
            h.update(value.numpy().tobytes())
    return dict(
        cursor=trainer.cursor,
        labels=trainer.clocks.dataset_labels,
        loss=trainer.last_loss,
        state_sha256=h.hexdigest(),
    )


def resume_check(path):
    policy = Policy(fixture_width=WIDTH, group_windows=3, piece_limit=2, min_labels=1)
    config = DFlash2TrainConfig(path.parent, updates=2, slots=16, head_rows=7, telemetry=False)
    trainer = TrainingCorpus(fixture("raw"), policy).trainer(tiny_model(), config)
    trainer.restore(path)
    trainer.step()
    print(json.dumps(trainer_state(trainer)))


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.raw, cls.fused, cls.resident = map(fixture, ("raw", "fused", "resident"))

    def test_three_seals_and_codec(self):
        matched = 0
        for family in (self.raw, self.fused):
            original = packed = changed = 0
            norm = error = 0.0
            h = hashlib.sha256()
            for i, row in enumerate(family.rows):
                _, tensors = family.read(i)
                x = tensors[family.kind]
                if family.kind == "raw":
                    resident = self.resident.read(i)[1]["raw"]
                    self.assertTrue(torch.equal(x, resident))
                    matched += x.numel()
                self.assertEqual(row.raw_sha256, self.raw.rows[i].raw_sha256)
                self.assertEqual(row.stream_sha256, self.raw.rows[i].stream_sha256)
                encoded = codec.encode_fused_int8_g128(
                    x.float().numpy(), np.ones(x.shape[1], np.float32)
                )
                h.update(encoded)
                original += x.nbytes
                packed += len(encoded)
                expected = codec.decode_fused_int8_g128(
                    encoded, expected_tokens=len(x), expected_hidden=x.shape[1]
                ).bfloat16()
                actual = int8_roundtrip(x)
                self.assertEqual(actual.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(expected, actual))
                changed += (x != actual).sum().item()
                norm += x.float().square().sum().item()
                error += (x.float() - actual.float()).square().sum().item()
            self.assertGreater(changed, 0)
            print(
                json.dumps(
                    dict(
                        kind=family.kind,
                        rows=len(family.rows),
                        bf16_bytes=original,
                        int8_bytes=packed,
                        changed=changed,
                        relative_l2=(error / norm) ** 0.5,
                        encoded_sha256=h.hexdigest(),
                    )
                )
            )
        self.assertEqual(matched, 654 * 33280)
        self.assertNotEqual(self.raw.complete_sha256, self.resident.complete_sha256)

    def test_windows_and_record_separation(self):
        for minimum, expected in ((15, [9, 9, 0, 0]), (3, [21, 21, 6, 6]), (1, [23, 23, 8, 8])):
            corpus = TrainingCorpus(
                self.raw, Policy(min_labels=minimum, group_windows=7, piece_limit=2, storage="bf16")
            )
            grouped = {}
            labels = 0
            for cursor in range(len(corpus)):
                cap, windows, piece = corpus.sample(cursor)
                self.assertEqual(
                    (piece, cap.windows, cap.fused, cap.fusion_sha256), (2, windows, False, None)
                )
                self.assertLessEqual(len(windows), 7)
                grouped.setdefault(cap.record_id, []).extend(windows)
                last = windows[-1].anchor
                self.assertFalse(cap.features[last:].count_nonzero().item())
                labels += sum(len(w.labels) for w in windows)
            for i, row in enumerate(self.raw.rows):
                name, data = self.raw.read(i)
                windows = grouped.get(name, [])
                self.assertEqual(len(windows), expected[i])
                for j, w in enumerate(windows):
                    self.assertEqual(w.anchor, row.prompt + j)
                    self.assertEqual(
                        w.labels, tuple(data["tokens"][w.anchor + 1 : w.anchor + 16].tolist())
                    )
                    for k in range(1, len(w.labels) + 1):
                        self.assertTrue(data["answer"][w.anchor + k])
                        self.assertTrue(data["next_answer"][w.anchor + k - 1])
            self.assertEqual(len(grouped), sum(v > 0 for v in expected))
            self.assertEqual(corpus.sample(len(corpus))[1], corpus.sample(0)[1])
            print(
                json.dumps(
                    dict(
                        min_labels=minimum, groups=len(corpus), anchors=sum(expected), labels=labels
                    )
                )
            )

    def test_int8_delivery_and_isolation(self):
        default = TrainingCorpus(self.raw)
        self.assertEqual(len(default), 2)
        cap, windows, _ = default.sample(0)
        end = windows[-1].anchor
        raw = self.raw.read(0)[1]["raw"][:end]
        expected = int8_roundtrip(raw)
        self.assertTrue(torch.equal(expected, cap.features[:end]))
        self.assertFalse(torch.equal(raw, cap.features[:end]))
        cap.features.zero_()
        self.assertTrue(torch.equal(expected, default.sample(0)[0].features[:end]))
        narrow = TrainingCorpus(self.raw, Policy(fixture_width=WIDTH))
        x = narrow.sample(0)[0].features[:end]
        self.assertTrue(
            torch.equal(x.view(end, 5, WIDTH), expected.view(end, 5, 6656)[:, :, :WIDTH])
        )
        self.assertNotEqual(default.dataset_sha256, narrow.dataset_sha256)

    def test_prefix_visibility(self):
        model = tiny_model()
        corpus = TrainingCorpus(self.raw, Policy(fixture_width=WIDTH, storage="bf16"))
        cap, windows, _ = corpus.sample(0)
        a, b = windows[0].anchor, windows[-1].anchor
        raw = self.raw.read(0)[1]["raw"]
        self.assertTrue(
            torch.equal(cap.features[:b], raw[:b].view(b, 5, 6656)[:, :, :WIDTH].reshape(b, -1))
        )
        with torch.no_grad():
            h = model.group_hidden(cap.features, cap.tokens, (a, b), slots=16)
            changed = cap.features.clone()
            changed[a:] = 10
            tokens = cap.tokens[: a + 1] + (71,) * (len(cap.tokens) - a - 1)
            y = model.group_hidden(changed, tokens, (a, b), slots=16)
            self.assertTrue(torch.equal(h[0], y[0]))
            self.assertGreater((h[1] - y[1]).abs().max().item(), 1e-4)
            changed[:a] = 0
            z = model.group_hidden(changed, tokens, (a, b), slots=16)
            self.assertGreater((h[0] - z[0]).abs().max().item(), 1e-4)
            print(
                json.dumps(
                    dict(
                        future_delta=(h[0] - y[0]).abs().max().item(),
                        prefix_delta=(h[0] - z[0]).abs().max().item(),
                    )
                )
            )

    def test_trainer_and_resume(self):
        policy = Policy(fixture_width=WIDTH, group_windows=3, piece_limit=2, min_labels=1)
        corpus = TrainingCorpus(self.raw, policy)
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            config = DFlash2TrainConfig(
                Path(tmp), updates=2, slots=16, head_rows=7, telemetry=False
            )
            model = tiny_model()
            trainer = corpus.trainer(model, config)
            cap, windows, _ = corpus.sample(0)
            reference = independent_loss(model, cap, windows)
            first = trainer.step()
            self.assertAlmostEqual(first, reference, delta=5e-6)
            self.assertGreater(trainer.last_gradient_norm, 0)
            path = trainer.save_checkpoint()
            expected = trainer.step()
            self.assertEqual(
                (trainer.cursor, trainer.clocks.dataset_labels, trainer.pieces), (2, 90, 4)
            )
            child = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    "from test_adapter import Path, resume_check, sys; resume_check(Path(sys.argv[1]))",
                    str(path),
                ],
                cwd=HERE,
                check=True,
                timeout=60,
                stdout=subprocess.PIPE,
            )
            self.assertEqual(trainer_state(trainer), json.loads(child.stdout))
            for bad in (
                replace(policy, storage="bf16"),
                replace(policy, group_windows=4),
                replace(policy, min_labels=3),
                replace(policy, piece_limit=1),
            ):
                changed = TrainingCorpus(self.raw, bad)
                with self.assertRaisesRegex(ValueError, "dataset mismatch"):
                    changed.trainer(model, config).restore(path)
            with self.assertRaisesRegex(ValueError, "dataset mismatch"):
                TrainingCorpus(self.resident, policy).trainer(model, config).restore(path)
            tail = TrainingCorpus(self.raw, replace(policy, group_windows=23))
            cap, windows, _ = tail.sample(2)
            reference_tail = independent_loss(model, cap, windows)
            actual_tail = tail.trainer(model, config).group_loss(cap, windows, 16).item()
            self.assertAlmostEqual(actual_tail, reference_tail, delta=5e-6)
            print(
                json.dumps(
                    dict(
                        steps=trainer.updates,
                        pieces=trainer.pieces,
                        labels=trainer.clocks.dataset_labels,
                        losses=[first, expected],
                        full_error=abs(reference - first),
                        tail_error=abs(reference_tail - actual_tail),
                        fresh_process_exact=True,
                        state_sha256=trainer_state(trainer)["state_sha256"],
                        parameters=sum(1 for _ in model.parameters()),
                        dataset=corpus.dataset_sha256,
                    )
                )
            )

    def test_policy_and_geometry(self):
        for kw in (
            dict(min_labels=0),
            dict(min_labels=16),
            dict(group_windows=True),
            dict(piece_limit=0),
            dict(storage="auto"),
            dict(fixture_width=6656),
        ):
            with self.assertRaises(ValueError):
                Policy(**kw)
        with self.assertRaisesRegex(ValueError, "independent FC"):
            TrainingCorpus(self.fused)
        for pin in (
            FusionBinding(PINS["raw"], ASSISTANT, "a" * 64),
            FusionBinding(PINS["fused"], ASSISTANT, ASSISTANT),
        ):
            with self.assertRaises(ValueError):
                TrainingCorpus(self.fused, binding=pin)
            with self.assertRaises(ValueError):
                TrainingCorpus(self.raw, binding=pin)
        corpus = TrainingCorpus(self.raw, Policy(fixture_width=WIDTH))
        for cursor in (-1, True, 1.0):
            with self.assertRaises(ValueError):
                corpus.sample(cursor)
        model = tiny_model()
        cfg = DFlash2TrainConfig(HERE, updates=1, slots=16)
        for bad in (replace(cfg, slots=4), replace(cfg, slots=15)):
            with self.assertRaises(ValueError):
                corpus.trainer(model, bad)
        with self.assertRaises(ValueError):
            TrainingCorpus(self.raw).trainer(model, cfg)
        original = model.geometry
        for bad in (
            replace(original, target_layers=(1, 13, 25, 37, 49)),
            replace(original, epsilon=1e-6),
            replace(original, logit_scale=0.196),
        ):
            model.geometry = bad
            with self.assertRaises(ValueError):
                corpus.trainer(model, cfg)
        model.geometry = original
        model.mask = 0
        with self.assertRaises(ValueError):
            corpus.trainer(model, cfg)

    def test_seal_receipts_and_lock(self):
        with self.assertRaisesRegex(ValueError, "complete digest"):
            SealedRun.open(self.raw.root, PINS["fused"])
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp) / "copy"
            shutil.copytree(self.fused.root, root)
            fd = os.open(root, os.O_DIRECTORY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                with self.assertRaises(BlockingIOError):
                    SealedRun.open(root, PINS["fused"])
            finally:
                os.close(fd)
            for name in (
                "specification.json",
                "protection.json",
                "shards/streams-00000.json",
                "shards/streams-00000.receipt",
                "rows/00000/record.json",
                "rows/00000/receipt.json",
            ):
                path = root / name
                before = path.read_bytes()
                path.write_bytes(b"{}\n")
                with self.assertRaises((ValueError, KeyError)):
                    SealedRun.open(root, PINS["fused"])
                path.write_bytes(before)
            run = SealedRun.open(root, PINS["fused"])
            path = root / "rows/00000/capture.safetensors"
            with path.open("r+b") as f:
                f.seek(-1, 2)
                byte = f.read(1)[0]
                f.seek(-1, 2)
                f.write(bytes([byte ^ 1]))
            with self.assertRaisesRegex(ValueError, "capture digest"):
                run.verify_all()
            path.unlink()
            path.symlink_to(root / "rows/00001/capture.safetensors")
            with self.assertRaises(ValueError):
                run.read(0)

    def test_reshashed_bad_inputs(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp) / "copy"
            shutil.copytree(self.raw.root, root)
            folder = root / "rows/00000"
            path = folder / "capture.safetensors"
            seal = read_json(root / "complete.json")

            def reseal():
                files = [
                    file_ref(folder / s, folder) for s in ("record.json", "capture.safetensors")
                ]
                (folder / "receipt.json").write_bytes(canonical_json(files))
                seal["rows"][0]["files"] = files
                (root / "complete.json").write_bytes(canonical_json(seal))
                return SealedRun.open(root, sha256_file(root / "complete.json"))

            for key, reason in (
                ("answer", "mask answer"),
                ("next_answer", "mask next_answer"),
                ("tokens", "capture tokens"),
                ("width", "geometry"),
                ("dtype", "dtype"),
                ("nan", "nonfinite"),
                ("changed", "raw tap digest"),
            ):
                tensors = load_file(self.raw.root / "rows/00000/capture.safetensors")
                if key in ("answer", "next_answer"):
                    tensors[key] = tensors[key].roll(1)
                elif key == "tokens":
                    tensors[key] = tensors[key].roll(1)
                elif key == "width":
                    tensors["raw"] = tensors["raw"][:, :-1].contiguous()
                elif key == "dtype":
                    tensors["raw"] = tensors["raw"].half()
                else:
                    tensors["raw"] = tensors["raw"].clone()
                    tensors["raw"][0, 0] = float("nan") if key == "nan" else 120
                save_file(tensors, path)
                with self.assertRaisesRegex(ValueError, reason):
                    reseal().read(0)
            original = read_json(folder / "record.json")
            for field, value, reason in (
                ("index", 1, "record binding"),
                ("terminal_id", None, "terminal"),
                ("counts", {}, "execution counters"),
                ("generated", [], "decisions"),
            ):
                (folder / "record.json").write_bytes(canonical_json(original | {field: value}))
                with self.assertRaisesRegex(ValueError, reason):
                    reseal()
            spec = read_json(root / "specification.json")
            for field, value, reason in (
                ("inputs", {"fixture": False}, "synthetic"),
                ("settings", {"hf_outputs": [2, 14, 26, 38, 50]}, "geometry"),
            ):
                bad = spec | {field: spec[field] | value}
                (root / "specification.json").write_bytes(canonical_json(bad))
                seal["run_sha256"] = canonical_identity(bad)
                with self.assertRaisesRegex(ValueError, reason):
                    reseal()

    def test_cpu_scan(self):
        for storage in ("bf16", "int8"):
            corpus = TrainingCorpus(self.raw, Policy(storage=storage, min_labels=1))
            times = []
            for _ in range(3):
                start = time.perf_counter()
                for i in range(len(corpus)):
                    cap, windows, _ = corpus.sample(i)
                    self.assertTrue(torch.isfinite(cap.features).all())
                    del cap
                times.append(time.perf_counter() - start)
            seconds = statistics.median(times)
            print(
                json.dumps(
                    dict(
                        storage=storage,
                        scan_seconds=seconds,
                        positions_per_s=654 / seconds,
                        anchors_per_s=62 / seconds,
                        maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    )
                )
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
