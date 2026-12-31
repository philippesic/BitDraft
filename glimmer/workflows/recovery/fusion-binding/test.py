from __future__ import annotations

import resource
import unittest
from dataclasses import replace

import numpy as np
import torch
from cpu import baseline, original
from fusion_binding import _receipt, load_fc_weight, open_synth1
from glimmer_writer import codec
from provenance import BF, FUSED, HERE, D, pairs, require
from torch.utils._python_dispatch import TorchDispatchMode
from train_input import Policy, TrainingCorpus
from trainer.dflash2_model import DFlash2Control, DFlash2Geometry, dflash2_shapes
from trainer.dflash2_trainer import DFlash2TrainConfig

from bitdraft.config import Optimization
from bitdraft.model.w1m import Table
from bitdraft.model.weights import fusion_identity

PIN = "8b1a1b4f2234c33bf46842fdccdd58719df7f33ee0be7cee27d85f1ec61a639c"
VOCAB = 202048


class CountFC(TorchDispatchMode):
    def __init__(self, operand):
        super().__init__()
        self.ptr = operand.data_ptr()
        self.calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten.mm.default and args[1].data_ptr() == self.ptr:
            self.calls += 1
        return func(*args, **(kwargs or {}))


def synthetic(fc, *, plain=True):
    cfg = DFlash2Geometry(
        layers=1,
        swa_pattern=(True,),
        intermediate=32,
        heads=1,
        kv_heads=1,
        head_dim=16,
        selector_rank=0,
        selector_top_k=0,
        conv_kernel_size=0,
    )
    rng = torch.Generator().manual_seed(113)
    tensors = {"fc.weight": fc}
    for name, shape in dflash2_shapes(cfg, VOCAB).items():
        if name not in tensors:
            tensors[name] = (
                torch.ones(shape) if len(shape) == 1 else torch.randn(shape, generator=rng) * 0.015
            )
    emb = torch.randn(1, D, generator=rng).to(BF).expand(VOCAB, -1)
    head = torch.zeros(1, D, dtype=BF).expand(VOCAB, -1)
    return DFlash2Control(
        tensors, emb, head, 201818, cfg, plain=plain, gate_up_bits=4 if plain else 8, vocab_dtype=BF
    )


class BinaryControl(unittest.TestCase):
    @torch.no_grad()
    def test_default_policy(self):
        require(not torch.cuda.is_available(), "CPU only")
        model = synthetic(load_fc_weight(), plain=False)
        config = DFlash2TrainConfig(output=HERE / "unused", updates=1, slots=16, telemetry=False)
        trainer = open_synth1(model, config)
        self.assertFalse(model.plain)
        self.assertEqual(len(trainer.corpus), 2)
        self.assertEqual(trainer.corpus.policy, Policy(storage="int8", min_labels=15))
        for i in range(2):
            cap, windows, _ = trainer.corpus.sample(i)
            self.assertEqual(len(windows), 9)
            self.assertTrue(cap.fused and cap.fusion_sha256 == PIN)
            with CountFC(model.fusion.operand) as trace:
                hidden = model.group_hidden(
                    cap.features, cap.tokens, (windows[-1].anchor,), 16, cap.fused
                )
            self.assertEqual(trace.calls, 0)
            self.assertTrue(torch.isfinite(hidden).all())
        trainer.verify_frozen()
        self.assertEqual(trainer.updates, 0)
        print("binary default policy, 2 groups of 9 windows, 0 FC calls, 0 updates")


class Verification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require(not torch.cuda.is_available(), "CPU only")
        cls.raw, cls.fused = pairs()
        cls.model = synthetic(load_fc_weight())
        cls.config = DFlash2TrainConfig(
            output=HERE / "unused",
            updates=1,
            slots=16,
            telemetry=False,
            optimization=Optimization(
                step_sizes={"norm": 2e-3, "feed_forward": 5e-3}, latent_multiple=None
            ),
        )
        cls.policy = Policy(min_labels=1)
        cls.trainer = open_synth1(cls.model, cls.config, cls.policy)
        cls.corpus = cls.trainer.corpus
        print(
            "model", fusion_identity(cls.model.fusion.operand), "dataset", cls.corpus.dataset_sha256
        )

    @torch.no_grad()
    def test_codec_and_forward(self):
        self.assertEqual(self.corpus.run.complete_sha256, FUSED)
        self.assertEqual(self.corpus.fusion_sha256, PIN)
        self.assertEqual(len(self.corpus), 4)
        self.assertEqual(self.corpus.policy.storage, "int8")
        self.trainer.verify_frozen()
        for i in range(4):
            cap, windows, _ = self.corpus.sample(i)
            self.assertTrue(cap.fused)
            self.assertEqual(cap.fusion_sha256, PIN)
            self.assertEqual(len(windows), [23, 23, 8, 8][i])
            y = self.fused.read(i)[1]["fused"]
            end = windows[-1].anchor
            payload = codec.encode_fused_int8_g128(y.float().numpy(), np.ones(D, dtype=np.float32))
            expected = codec.decode_fused_int8_g128(
                payload, expected_tokens=len(y), expected_hidden=D
            ).to(BF)
            self.assertTrue(torch.equal(cap.features[:end], expected[:end]))
            self.assertEqual(cap.features[end:].count_nonzero().item(), 0)
            changed = (cap.features[:end] != y[:end]).sum().item()
            self.assertGreater(changed, 0)
            with CountFC(self.model.fusion.operand) as counter:
                hidden = self.model.group_hidden(cap.features, cap.tokens, (end,), 16, cap.fused)
            self.assertEqual(counter.calls, 0)
            self.assertTrue(torch.isfinite(hidden).all())
            zero = self.model.group_hidden(
                torch.zeros_like(cap.features), cap.tokens, (end,), 16, True
            )
            self.assertFalse(torch.equal(hidden, zero))
            x = self.raw.read(i)[1]["raw"]
            with CountFC(self.model.fusion.operand) as raw_counter:
                control = self.model.group_hidden(x, cap.tokens, (end,), 16, False)
            self.assertEqual(raw_counter.calls, 1)
            self.assertTrue(torch.isfinite(control).all())
            print(
                "row",
                i,
                "visible",
                end,
                "INT8 changed",
                changed,
                "FC calls raw/fused",
                raw_counter.calls,
                counter.calls,
            )
        self.trainer.verify_frozen()
        self.assertEqual(self.trainer.updates, 0)

    def test_policy(self):
        other = open_synth1(self.model, self.config, Policy(storage="bf16"))
        self.assertNotEqual(other.corpus.dataset_sha256, self.corpus.dataset_sha256)
        self.assertEqual(len(other.corpus), 2)
        cap, windows, _ = other.corpus.sample(0)
        end = windows[-1].anchor
        self.assertTrue(torch.equal(cap.features[:end], self.fused.read(0)[1]["fused"][:end]))
        with self.assertRaisesRegex(ValueError, "independent FC"):
            TrainingCorpus(self.fused)
        with self.assertRaisesRegex(ValueError, "full-width"):
            open_synth1(self.model, self.config, Policy(fixture_width=32))
        with self.assertRaisesRegex(ValueError, "optimizer groups"):
            open_synth1(self.model, replace(self.config, optimization=Optimization()))
        with self.assertRaisesRegex(ValueError, "slots mismatch"):
            open_synth1(self.model, replace(self.config, slots=8))
        with self.assertRaisesRegex(ValueError, "raw input"):
            TrainingCorpus(self.raw, binding=self.corpus.binding)

    def test_negative(self):
        correct = self.model.fusion
        try:
            for load in (original, baseline):
                self.model.fusion = Table(load())
                with self.assertRaisesRegex(ValueError, "model FC differs"):
                    open_synth1(self.model, self.config)
                with self.assertRaisesRegex(ValueError, "fusion table identities differ"):
                    self.corpus.trainer(self.model, self.config)
                print("trainer rejected", load.__name__)
                self.model.fusion = correct
            correct.operand.requires_grad_(True)
            with self.assertRaisesRegex(ValueError, "frozen CPU"):
                open_synth1(self.model, self.config)
        finally:
            correct.operand.requires_grad_(False)
            self.model.fusion = correct
        self.trainer.verify_frozen()

    def test_receipt(self):
        data = (HERE / "replay.json").read_bytes()
        self.assertEqual(_receipt(data)["fusion_identity"], PIN)
        with self.assertRaisesRegex(ValueError, "unverified replay"):
            _receipt(data.replace(PIN.encode(), b"0" * 64))

    def test_version_and_digest(self):
        correct = self.model.fusion
        try:
            self.model.fusion = Table(correct.operand)
            trainer = self.corpus.trainer(self.model, self.config)
            operand = self.model.fusion.operand
            before = operand[0, 0].clone()
            operand[0, 0].add_(1)
            with self.assertRaisesRegex(ValueError, "fusion table identities differ"):
                self.corpus.trainer(self.model, self.config)
            with self.assertRaisesRegex(ValueError, "buffer mutated"):
                trainer.verify_frozen()
            operand[0, 0].copy_(before)
            self.assertEqual(fusion_identity(operand), PIN)
            with self.assertRaisesRegex(ValueError, "buffer mutated"):
                trainer.verify_frozen()
        finally:
            self.model.fusion = correct
        self.trainer.verify_frozen()
        print("trainer rejected in-place change and restoration")


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False)
    print("peak RSS KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    raise SystemExit(int(not result.result.wasSuccessful()))
