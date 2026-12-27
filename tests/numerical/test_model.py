import math
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from bitdraft.config import PLAIN_GROUPS
from bitdraft.io import integer, read_json, record, sequence
from bitdraft.model.w1m import (
    W1M,
    FeedForwardTable,
    Geometry,
    Layer,
    Projection,
    Sign,
    cache_storage,
    hard_sign,
    rms,
    rope,
)
from bitdraft.model.weights import TAPS, fusion_identity, load_fc, load_w1m, shapes
from bitdraft.wsp.quantize import DEFAULT_MASK_TOKEN_ID
from tests.numerical.fixtures import (
    build_tiny_w1m,
    make_tiny_inputs,
    tiny_geometry,
    write_tiny_gguf,
)


def _scalar_projection(
    x: list[list[float]],
    w: list[list[float]],
    scale: list[float],
    midpoint: list[float],
    log_gain: list[float],
    log_clip: float,
    bits: int,
) -> list[list[float]]:
    maximum = (1 << (bits - 1)) - 1
    bound = math.exp(log_clip)
    step = bound / maximum
    gains = [math.exp(g) for g in log_gain]
    out: list[list[float]] = []
    for row in x:
        codes = []
        for val, gain in zip(row, gains, strict=True):
            clipped = max(-bound, min(bound, val * gain))
            code = max(-maximum, min(maximum, round(clipped * (maximum / bound))))
            codes.append(float(code))
        code_sum = sum(codes) * step
        y_row = []
        for w_row, s_val, m_val in zip(w, scale, midpoint, strict=True):
            dot = sum(c * (1.0 if wt >= 0.0 else -1.0) for c, wt in zip(codes, w_row, strict=True))
            y_row.append(dot * max(0.0, s_val) * step + code_sum * m_val)
        out.append(y_row)
    return out


class TestModelMath(unittest.TestCase):
    def test_default_geometry_matches_header_fixture(self) -> None:
        fixture = read_json(Path("tests/fixtures/he4-initializer-header.json"))
        default_geom = Geometry()
        expected_shapes = {
            name: tuple(integer(v) for v in sequence(raw_shape))
            for name, raw_shape in record(fixture["tensor_shapes"]).items()
        }
        self.assertEqual(shapes(default_geom), expected_shapes)
        self.assertEqual(list(TAPS), list(sequence(fixture["target_layers"])))
        self.assertEqual(DEFAULT_MASK_TOKEN_ID, fixture["mask"])

    def test_projection_scalar_oracle(self) -> None:
        x_vals = [[0.25, -0.6, 0.9, -0.1], [-0.4, 0.35, -0.8, 0.5]]
        w_vals = [[0.3, -0.5, 0.0, 0.8], [-0.2, 0.7, -0.9, 0.1]]
        gain_vals = [0.1, -0.15, 0.2, 0.05]
        mid_vals = [0.04, -0.02]
        for bits in (4, 8):
            x = torch.tensor(x_vals, dtype=torch.float32, requires_grad=True)
            w = torch.tensor(w_vals, dtype=torch.float32)
            gain = torch.nn.Parameter(torch.tensor(gain_vals, dtype=torch.float32))
            clip = torch.nn.Parameter(torch.tensor(math.log(0.75), dtype=torch.float32))
            proj = Projection(w, bits, gain, clip)
            with torch.no_grad():
                proj.midpoint.copy_(torch.tensor(mid_vals, dtype=torch.float32))
            out = proj(x)
            oracle = torch.tensor(
                _scalar_projection(
                    x_vals,
                    w_vals,
                    proj.scale.detach().tolist(),
                    mid_vals,
                    gain_vals,
                    math.log(0.75),
                    bits,
                ),
                dtype=torch.float32,
            )
            self.assertTrue(torch.allclose(out, oracle, atol=1e-6))
            out.sum().backward()
            self.assertIsNotNone(x.grad)
            self.assertIsNotNone(proj.latent_sign.grad)
            self.assertIsNotNone(proj.scale.grad)
            self.assertIsNotNone(proj.midpoint.grad)
            self.assertIsNotNone(proj.log_gain.grad)
            self.assertIsNotNone(proj.log_clip.grad)

    def test_sign_hard_sign_and_ste_boundaries(self) -> None:
        with self.assertRaises(RuntimeError):
            Sign()
        raw = torch.tensor([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0], requires_grad=True)
        signed = hard_sign(raw)
        self.assertEqual(signed.tolist(), [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0])
        weights = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        (signed * weights).sum().backward()
        self.assertIsNotNone(raw.grad)
        assert raw.grad is not None
        self.assertEqual(raw.grad.tolist(), [0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0])
        with self.assertRaises(ValueError):
            hard_sign(torch.zeros(2, dtype=torch.float16))

    def test_rope_and_rms_parity(self) -> None:
        gen = torch.Generator().manual_seed(11)
        x = torch.randn((5, 3, 8), generator=gen, dtype=torch.float32)
        w = torch.randn(8, generator=gen, dtype=torch.float32)
        got_rms = rms(x, w, 1e-6)
        manual_rms = x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w
        self.assertTrue(torch.allclose(got_rms, manual_rms, atol=1e-6))

        zero_pos = torch.zeros(5, dtype=torch.int64)
        self.assertTrue(torch.allclose(rope(x, zero_pos, 1e7), x, atol=1e-6))
        pos = torch.tensor([0, 1, 2, 5, 11], dtype=torch.int64)
        rot = rope(x, pos, 1e7)
        self.assertTrue(torch.allclose(rot.norm(dim=-1), x.norm(dim=-1), atol=1e-5))
        q_vec = x[:1]
        k_vec = x[1:2]
        dot_a = (rope(q_vec, torch.tensor([7]), 1e7) * rope(k_vec, torch.tensor([3]), 1e7)).sum()
        dot_b = (rope(q_vec, torch.tensor([17]), 1e7) * rope(k_vec, torch.tensor([13]), 1e7)).sum()
        self.assertTrue(torch.allclose(dot_a, dot_b, atol=1e-5))

    def test_arithmetic_reference_fixture_parity(self) -> None:
        ref = read_json(Path("tests/fixtures/arithmetic-reference.json"))
        cons = record(ref["construction"])
        proj_ref = record(ref["projection"])
        x = torch.tensor(cons["projection_inputs"], dtype=torch.float32, requires_grad=True)
        w = torch.tensor(cons["projection_weights"], dtype=torch.float32)
        gain = torch.nn.Parameter(torch.tensor(cons["gain"], dtype=torch.float32))
        clip = torch.nn.Parameter(
            torch.tensor(math.log(float(str(cons["clip"]))), dtype=torch.float32)
        )
        proj = Projection(w, 4, gain, clip)
        with torch.no_grad():
            proj.midpoint.copy_(torch.tensor(cons["midpoint"], dtype=torch.float32))
        out = proj(x)
        self.assertTrue(
            torch.allclose(out, torch.tensor(proj_ref["output"], dtype=torch.float32), atol=1e-6)
        )
        out.sum().backward()
        assert x.grad is not None
        self.assertTrue(
            torch.allclose(
                x.grad, torch.tensor(proj_ref["input_grad"], dtype=torch.float32), atol=1e-6
            )
        )
        grads_ref = record(proj_ref["gradients"])
        for attr in ("latent_sign", "log_clip", "log_gain", "midpoint", "scale"):
            param = getattr(proj, attr)
            self.assertTrue(
                torch.allclose(
                    param.grad, torch.tensor(grads_ref[attr], dtype=torch.float32), atol=1e-6
                )
            )
        opt = torch.optim.AdamW(
            [proj.latent_sign, proj.scale, proj.midpoint, proj.log_gain, proj.log_clip],
            lr=1e-4,
            weight_decay=0.0,
            foreach=False,
        )
        opt.step()
        upd_ref = record(proj_ref["updated"])
        for attr in ("latent_sign", "log_clip", "log_gain", "midpoint", "scale"):
            param = getattr(proj, attr)
            self.assertTrue(
                torch.allclose(
                    param.detach(), torch.tensor(upd_ref[attr], dtype=torch.float32), atol=1e-6
                )
            )

        geom = Geometry(
            hidden=4, intermediate=8, heads=2, kv_heads=1, head_dim=2, layers=1, slots=16, taps=1
        )

        def mat(r: int, c: int) -> torch.Tensor:
            return torch.sin(torch.arange(r * c, dtype=torch.float32) * 0.37).view(r, c) * 0.1

        layer_tensors = {
            "blk.0.attn_norm.weight": torch.ones(4),
            "blk.0.attn_q_norm.weight": torch.ones(2),
            "blk.0.attn_k_norm.weight": torch.ones(2),
            "blk.0.ffn_norm.weight": torch.ones(4),
            "blk.0.attn_q.weight": mat(4, 4),
            "blk.0.attn_k.weight": mat(2, 4),
            "blk.0.attn_v.weight": mat(2, 4),
            "blk.0.attn_output.weight": mat(4, 4),
            "blk.0.ffn_gate.weight": mat(8, 4),
            "blk.0.ffn_up.weight": mat(8, 4),
            "blk.0.ffn_down.weight": mat(4, 8),
        }
        layer = Layer(layer_tensors, "blk.0.", geom)
        enc = (
            torch.cos(torch.arange(12, dtype=torch.float32) * 0.23).view(3, 4) * 0.1
        ).requires_grad_()
        st = (
            torch.sin(torch.arange(64, dtype=torch.float32) * 0.13).view(16, 4) * 0.1
        ).requires_grad_()
        ctx = layer.context(enc, torch.arange(3))
        pos = (3 + torch.arange(16))[None, :]
        allowed = torch.ones((1, 16, 3), dtype=torch.bool)
        layer_out = layer.group(st, ctx, pos, allowed, None)
        layer_ref = record(ref["layer"])
        self.assertTrue(
            torch.allclose(
                layer_out, torch.tensor(layer_ref["output"], dtype=torch.float32), atol=1e-5
            )
        )
        layer_out.sum().backward()
        assert enc.grad is not None and st.grad is not None
        self.assertTrue(
            torch.allclose(
                enc.grad, torch.tensor(layer_ref["encoded_grad"], dtype=torch.float32), atol=1e-5
            )
        )
        self.assertTrue(
            torch.allclose(
                st.grad, torch.tensor(layer_ref["state_grad"], dtype=torch.float32), atol=1e-4
            )
        )

    def test_cache_storage_rounding_ste_and_overflow(self) -> None:
        x = torch.tensor(
            [0.1234567, -1.9876543, 3.1415926], dtype=torch.float32, requires_grad=True
        )
        y = cache_storage(x)
        self.assertTrue(torch.equal(y, x.half().float()))
        weights = torch.tensor([2.0, -3.0, 5.0])
        (y * weights).sum().backward()
        assert x.grad is not None
        self.assertTrue(torch.equal(x.grad, weights))
        with self.assertRaises(ValueError):
            cache_storage(torch.tensor([1e5], dtype=torch.float32))


class TestModelGraph(unittest.TestCase):
    def _small_six_layer(self) -> tuple[W1M, torch.Tensor, tuple[int, ...]]:
        geom = Geometry(
            hidden=16,
            intermediate=32,
            heads=2,
            kv_heads=1,
            head_dim=8,
            layers=6,
            slots=8,
            taps=8,
            window=4,
        )
        tensors, vocab = build_tiny_w1m(geom, vocab=32, seed=19)
        model = W1M(tensors, vocab, mask=31, geometry=geom)
        gen = torch.Generator().manual_seed(23)
        features = (
            torch.randn((12, geom.taps * geom.hidden), generator=gen, dtype=torch.float32) * 0.2
        )
        tokens = tuple((i * 3 + 1) % 30 for i in range(12))
        return model, features, tokens

    def test_six_layer_group_hidden_matches_forward(self) -> None:
        model, features, tokens = self._small_six_layer()
        fused_features = F.linear(features, model.fusion.operand)
        anchors = (0, 2, 5)
        for is_fused, feat in ((False, features), (True, fused_features)):
            grouped = model.scores(
                model.group_hidden(feat, tokens, anchors, slots=4, fused=is_fused)
            )
            for idx, anchor in enumerate(anchors):
                single = model.forward(feat, tokens, anchor, slots=4, fused=is_fused)
                self.assertTrue(torch.allclose(grouped[idx], single, atol=1e-5))

    def test_group_gradient_equals_mean_of_window_gradients(self) -> None:
        model, features, tokens = self._small_six_layer()
        anchors = (0, 2, 4)
        model.zero_grad(set_to_none=True)
        grouped = model.scores(model.group_hidden(features, tokens, anchors, slots=4))
        targets = torch.tensor([[tokens[a + s] for s in range(1, 4)] for a in anchors])
        loss = F.cross_entropy(grouped[:, 1:, :].reshape(-1, 32), targets.reshape(-1))
        loss.backward()
        group_grads = {
            name: param.grad.detach().clone()
            for name, param in model.named_parameters()
            if param.grad is not None
        }

        accum: dict[str, torch.Tensor] = {}
        for idx, anchor in enumerate(anchors):
            model.zero_grad(set_to_none=True)
            single = model.forward(features, tokens, anchor, slots=4)
            s_loss = F.cross_entropy(single[1:, :], targets[idx])
            s_loss.backward()
            for name, param in model.named_parameters():
                if param.grad is not None:
                    grad = param.grad.detach() / len(anchors)
                    accum[name] = grad if name not in accum else accum[name] + grad

        self.assertEqual(set(group_grads), set(accum))
        for name, expected in accum.items():
            self.assertTrue(torch.allclose(group_grads[name], expected, atol=1e-4), name)

    def test_baseline_k_load_and_fusion_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=6)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=1)
            model = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)
            fc_operand, fc_sha = load_fc(inputs.baseline, geometry=geom)
            self.assertTrue(torch.equal(model.fusion.operand, fc_operand))
            self.assertEqual(fusion_identity(model.fusion.operand), fc_sha)
            self.assertIsNotNone(model.source_sha256)
            self.assertIsNotNone(model.baseline_sha256)
            self.assertIsNotNone(model.vocabulary_sha256)
            frozen_b, trained_b = model.resident_bytes()
            self.assertGreater(frozen_b, 0)
            self.assertGreater(trained_b, 0)

            bad_taps = Path(tmp) / "bad-taps.gguf"
            write_tiny_gguf(
                bad_taps, geom, {}, inputs.mask, extra_meta={"dflash.target_layers": [0, 1]}
            )
            with self.assertRaises(ValueError):
                load_w1m(bad_taps, inputs.baseline, inputs.vocabulary, geometry=geom)

    def test_plain_feed_forward_table_forward_and_update(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=2)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=1)
            model = load_w1m(
                inputs.source,
                inputs.baseline,
                inputs.vocabulary,
                geometry=geom,
                plain=True,
                latent_multiple=None,
            )
            self.assertTrue(model.plain)
            for block in model.blocks:
                assert isinstance(block, Layer)
                self.assertIsInstance(block.gate, FeedForwardTable)
                self.assertIsInstance(block.up, FeedForwardTable)
                self.assertIsInstance(block.down, FeedForwardTable)
            self.assertEqual(set(model.parameter_groups()), set(PLAIN_GROUPS))
            frozen_before = {k: v.clone() for k, v in model.named_buffers()}
            ffn_before = {
                k: p.detach().clone() for k, p in model.named_parameters() if k.endswith(".operand")
            }
            gen = torch.Generator().manual_seed(31)
            feats = torch.randn((8, geom.taps * geom.hidden), generator=gen) * 0.1
            logits = model.forward(feats, (1, 2, 3, 4, 5, 6, 7, 8), anchor=2, slots=4)
            loss = F.cross_entropy(logits[1:], torch.tensor([4, 5, 6]))
            opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            for name, buf in model.named_buffers():
                self.assertTrue(torch.equal(buf, frozen_before[name]))
            changed = any(
                not torch.equal(p.detach(), ffn_before[name])
                for name, p in model.named_parameters()
                if name in ffn_before
            )
            self.assertTrue(changed)
