from __future__ import annotations

import os
import unittest
from dataclasses import replace

import reviewed_input as reader
import torch
import upstream
from geometry import check_mask, mask
from prepare import SHORT
from replay import PLAN_PIN, compare_short
from sealed_input import require
from source_rows import HERE, SHORT_REF, example, reopen, reviewed_plan
from witness import observe

from bitdraft.io import read_json, sha256_file


class Probe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        cfg = upstream.Qwen3Config(
            hidden_size=16,
            head_dim=128,
            num_attention_heads=32,
            num_key_value_heads=8,
            num_hidden_layers=5,
            is_causal=False,
            use_sliding_window=True,
            sliding_window=2048,
            layer_types=["sliding_attention"] * 5,
            rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
        )
        self.attn = upstream.Qwen3DFlashAttention(cfg, 0).bfloat16().eval()
        self.rope = upstream.Qwen3RotaryEmbedding(cfg)

    def forward(self, target_hidden, noise_embedding, position_ids, attention_mask=None):
        rotation = self.rope(noise_embedding, position_ids)
        x = noise_embedding
        for _ in range(5):
            x, _ = self.attn(x, target_hidden, rotation, attention_mask)
        return x


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require(
            not torch.cuda.is_initialized() and os.environ["CUDA_VISIBLE_DEVICES"] == "", "CPU only"
        )
        require(sha256_file(HERE / "plan.json") == PLAN_PIN, "plan")
        cls.data = read_json(HERE / "plan.json")
        cls.root = reader.WRITER / "synthetic/short02"
        cls.entry = cls.data["short02"][0]
        ex = reopen(cls.root, cls.entry, True)
        cls.row = reader.RawRow(ex.raw, ex.tokens, ex.meta)

    def test_reopen(self):
        for name, entries in self.data.items():
            for entry in entries:
                x = reopen(reader.WRITER / "synthetic" / name, entry, True)
                self.assertEqual(x.anchors[-1], entry["alignment"]["last"])
                self.assertEqual(len(x.tokens), x.meta["prompt"] + x.meta["stored"])
                self.assertFalse(torch.cuda.is_initialized())

    def test_deny_fixtures_as_reviewed(self):
        with self.assertRaisesRegex(ValueError, "unsupported"):
            example(self.row, False)
        with self.assertRaisesRegex(ValueError, "pilot bound"):
            reviewed_plan("short02", "fixture", SHORT)
        with self.assertRaisesRegex(ValueError, "fixture mismatch"):
            reader._binding(self.root, SHORT, False)
        with self.assertRaisesRegex(ValueError, "plain local name"):
            reviewed_plan("../synthetic/short02", "fixture", replace(SHORT, count=2))

    def test_rebinding(self):
        for key in ("record_sha256", "raw_sha256", "capture_sha256", "run_sha256", "tokens_sha256"):
            changed = self.entry | dict(meta=self.entry["meta"] | {key: "0" * 64})
            with self.assertRaises(ValueError):
                reopen(self.root, changed, True)
        altered = self.row.raw.clone()
        altered[-1, 0] += 100
        with self.assertRaisesRegex(ValueError, "tap identity"):
            example(replace(self.row, raw=altered), True)
        ids = self.row.tokens.clone()
        ids[-1] += 1
        with self.assertRaisesRegex(ValueError, "token identity"):
            example(replace(self.row, tokens=ids), True)

    def test_limits_and_mode(self):
        for limit in (0, 33, True):
            with self.assertRaises(ValueError):
                example(self.row, True, limit)
        self.assertEqual(example(self.row, True, 1).anchors, range(148, 149))
        for n in (149, 4097):
            with self.assertRaisesRegex(ValueError, "ineligible length"):
                example(replace(self.row, tokens=torch.zeros(n, dtype=torch.int64)), True)
        for patch in (
            dict(mode="sampled_label_agreement"),
            dict(training_approved=True),
            dict(head="streamed"),
        ):
            with self.assertRaises(ValueError):
                example(replace(self.row, meta=self.row.meta | patch), True)

    def test_reference_gate(self):
        ref = read_json(SHORT_REF)
        row = ref["greedy_prefix"][0]
        compare_short(row, ref)
        with self.assertRaisesRegex(ValueError, "short reference"):
            compare_short(row | dict(traces={}), ref)

    def test_mask_boundary(self):
        for a in (148, 2032, 2033, 2047, 2048, 2049, 3584, 4080, 4094):
            self.assertEqual(check_mask(a), min(16, max(0, a + 16 - 2048)))
            actual = mask(a)[0, 0]
            for j in range(16):
                self.assertEqual(int(actual[j].sum()), min(a, 2047 - j) + 16)
                self.assertTrue(actual[j, a:].all())
                self.assertEqual(int(actual[j].int().argmax()), max(0, a + j - 2047))

    @torch.inference_mode()
    def test_real_attention_path(self):
        torch.manual_seed(31)
        model = Probe()
        a = 2049
        x = torch.randn(1, a, 16, dtype=torch.bfloat16)
        emb = torch.randn(a + 1, 16, dtype=torch.bfloat16)
        noise = torch.randn(1, 16, dtype=torch.bfloat16)
        kwargs = dict(
            position_ids=torch.arange(a + 16)[None],
            target_hidden=x,
            noise_embedding=torch.cat((emb[a:], noise.expand(15, -1)))[None],
        )
        for inclusive in (False, True):
            with observe(model, [a], emb, noise, inclusive) as result:
                model(**kwargs)
            self.assertEqual(result["sdpa"], 5)
            self.assertEqual(result["mask_override"], int(inclusive))
        for patch in (
            dict(position_ids=kwargs["position_ids"] + 1),
            dict(target_hidden=torch.cat((x, x[:, :1]), 1)),
            dict(noise_embedding=torch.zeros_like(kwargs["noise_embedding"])),
        ):
            with self.assertRaises(ValueError), observe(model, [a], emb, noise):
                model(**(kwargs | patch))
        model.attn.sliding_window = 2049
        with self.assertRaisesRegex(ValueError, "SDPA"), observe(model, [a], emb, noise):
            model(**kwargs)


if __name__ == "__main__":
    unittest.main()
