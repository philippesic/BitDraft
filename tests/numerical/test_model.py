import math
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from bitdraft.config import PLAIN_GROUPS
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
        codes = [
            float(
                max(
                    -maximum,
                    min(maximum, round(max(-bound, min(bound, v * g)) * (maximum / bound))),
                )
            )
            for v, g in zip(row, gains, strict=True)
        ]
        code_sum = sum(codes) * step
        out.append(
            [
                sum(c * (1.0 if wt >= 0.0 else -1.0) for c, wt in zip(codes, wr, strict=True))
                * max(0.0, s)
                * step
                + code_sum * m
                for wr, s, m in zip(w, scale, midpoint, strict=True)
            ]
        )
    return out


class TestModelMath(unittest.TestCase):
    def test_projection_scalar_oracle(self) -> None:
        g = Geometry()
        self.assertEqual(
            (g.hidden, g.intermediate, g.layers, g.slots, TAPS),
            (2560, 9216, 6, 16, (2, 6, 10, 14, 18, 22, 26, 30)),
        )
        self.assertEqual(len(shapes(g)), 69)
        x_vals = [[0.25, -0.6, 0.9, -0.1], [-0.4, 0.35, -0.8, 0.5]]
        w_vals = [[0.3, -0.5, 0.0, 0.8], [-0.2, 0.7, -0.9, 0.1]]
        gain_vals, mid_vals = [0.1, -0.15, 0.2, 0.05], [0.04, -0.02]
        for bits in (4, 8):
            x = torch.tensor(x_vals, dtype=torch.float32, requires_grad=True)
            proj = Projection(
                torch.tensor(w_vals),
                bits,
                torch.nn.Parameter(torch.tensor(gain_vals)),
                torch.nn.Parameter(torch.tensor(math.log(0.75))),
            )
            with torch.no_grad():
                proj.midpoint.copy_(torch.tensor(mid_vals))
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
                )
            )
            self.assertTrue(torch.allclose(out, oracle, atol=1e-6))
            out.sum().backward()
            for t in (x, proj.latent_sign, proj.scale, proj.midpoint, proj.log_gain, proj.log_clip):
                self.assertIsNotNone(t.grad)

    def test_sign_hard_sign_and_ste_boundaries(self) -> None:
        with self.assertRaises(RuntimeError):
            Sign()
        raw = torch.tensor([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0], requires_grad=True)
        signed = hard_sign(raw)
        self.assertEqual(signed.tolist(), [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0])
        (signed * torch.arange(1.0, 8.0)).sum().backward()
        assert raw.grad is not None
        self.assertEqual(raw.grad.tolist(), [0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0])

    def test_rope_and_rms_parity(self) -> None:
        gen = torch.Generator().manual_seed(11)
        x = torch.randn((5, 3, 8), generator=gen)
        w = torch.randn(8, generator=gen)
        self.assertTrue(
            torch.allclose(
                rms(x, w, 1e-6),
                x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w,
                atol=1e-6,
            )
        )
        self.assertTrue(
            torch.allclose(rope(x, torch.zeros(5, dtype=torch.int64), 1e7), x, atol=1e-6)
        )
        dot_a = (rope(x[:1], torch.tensor([7]), 1e7) * rope(x[1:2], torch.tensor([3]), 1e7)).sum()
        dot_b = (rope(x[:1], torch.tensor([17]), 1e7) * rope(x[1:2], torch.tensor([13]), 1e7)).sum()
        self.assertTrue(torch.allclose(dot_a, dot_b, atol=1e-5))

    def test_cache_storage_rounding_ste_and_overflow(self) -> None:
        x = torch.tensor([0.1234567, -1.9876543, 3.1415926], requires_grad=True)
        y = cache_storage(x)
        self.assertTrue(torch.equal(y, x.half().float()))
        weights = torch.tensor([2.0, -3.0, 5.0])
        (y * weights).sum().backward()
        assert x.grad is not None
        self.assertTrue(torch.equal(x.grad, weights))
        with self.assertRaises(ValueError):
            cache_storage(torch.tensor([1e5]))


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
        gen = torch.Generator().manual_seed(23)
        return (
            W1M(tensors, vocab, mask=31, geometry=geom),
            torch.randn((12, geom.taps * geom.hidden), generator=gen) * 0.2,
            tuple((i * 3 + 1) % 30 for i in range(12)),
        )

    def test_six_layer_group_hidden_matches_forward(self) -> None:
        model, features, tokens = self._small_six_layer()
        for is_fused, feat in ((False, features), (True, F.linear(features, model.fusion.operand))):
            grouped = model.scores(
                model.group_hidden(feat, tokens, (0, 2, 5), slots=4, fused=is_fused)
            )
            for idx, anchor in enumerate((0, 2, 5)):
                self.assertTrue(
                    torch.allclose(
                        grouped[idx],
                        model.forward(feat, tokens, anchor, slots=4, fused=is_fused),
                        atol=1e-5,
                    )
                )

    def test_group_gradient_equals_mean_of_window_gradients(self) -> None:
        model, features, tokens = self._small_six_layer()
        anchors = (0, 2, 4)
        targets = torch.tensor([[tokens[a + s] for s in range(1, 4)] for a in anchors])
        model.zero_grad(set_to_none=True)
        F.cross_entropy(
            model.scores(model.group_hidden(features, tokens, anchors, slots=4))[:, 1:, :].reshape(
                -1, 32
            ),
            targets.reshape(-1),
        ).backward()
        group_grads = {
            n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None
        }
        accum: dict[str, torch.Tensor] = {}
        for idx, anchor in enumerate(anchors):
            model.zero_grad(set_to_none=True)
            F.cross_entropy(
                model.forward(features, tokens, anchor, slots=4)[1:, :], targets[idx]
            ).backward()
            for n, p in model.named_parameters():
                if p.grad is not None:
                    g = p.grad.detach() / len(anchors)
                    accum[n] = g if n not in accum else accum[n] + g
        for n, expected in accum.items():
            self.assertTrue(torch.allclose(group_grads[n], expected, atol=1e-4), n)

    def test_sliding_window_context_slice_matches_full_prefix_and_no_grad_parity(self) -> None:
        model, features, tokens = self._small_six_layer()
        anchors = (6, 8)
        with torch.no_grad():
            no_grad_out = model.group_hidden(features, tokens, anchors, slots=3)
        grad_out = model.group_hidden(features, tokens, anchors, slots=3)
        self.assertTrue(torch.equal(no_grad_out, grad_out.detach()))
        for idx, anchor in enumerate(anchors):
            single = model.forward(features, tokens, anchor, slots=3)
            self.assertTrue(torch.allclose(model.scores(no_grad_out)[idx], single, atol=1e-5))
        geom_w1 = Geometry(
            hidden=16,
            intermediate=32,
            heads=2,
            kv_heads=1,
            head_dim=8,
            layers=2,
            slots=4,
            taps=8,
            window=1,
        )
        t1, v1 = build_tiny_w1m(geom_w1, vocab=32, seed=41)
        m1 = W1M(t1, v1, mask=31, geometry=geom_w1)
        out1 = m1.group_hidden(features, tokens, (5, 7), slots=3)
        self.assertTrue(torch.isfinite(out1).all())

    def test_t18_sliding_window_prefix_slice_forward_and_backward_parity(self) -> None:
        from typing import cast

        model, features, tokens = self._small_six_layer()
        # window=4, anchors=(6, 8) -> ctx_start = 6 - 4 + 1 = 3 > 0; last = 8, sliced len = 5
        anchors = (6, 8)
        targets = torch.tensor([[tokens[a + s] for s in range(1, 3)] for a in anchors])
        block0 = cast(Layer, model.blocks[0])
        block_last = cast(Layer, model.blocks[-1])
        orig_ctx0 = block0.context
        orig_ctxl = block_last.context
        seen: list[tuple[int, int]] = []

        def _run_with_spy(*, disable_slice: bool) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            seen.clear()

            def spy0(
                encoded: torch.Tensor,
                positions: torch.Tensor,
                update: object = None,
                rope_tables: tuple[torch.Tensor, torch.Tensor] | None = None,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                seen.append((0, int(encoded.shape[0])))
                return orig_ctx0(encoded, positions, None, rope_tables)

            def spyl(
                encoded: torch.Tensor,
                positions: torch.Tensor,
                update: object = None,
                rope_tables: tuple[torch.Tensor, torch.Tensor] | None = None,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                seen.append((model.geometry.layers - 1, int(encoded.shape[0])))
                return orig_ctxl(encoded, positions, None, rope_tables)

            block0.context = spy0  # type: ignore[method-assign]
            block_last.context = spyl  # type: ignore[method-assign]
            gate0 = cast(Projection, block0.gate)
            gate0.recorded = [] if disable_slice else None
            try:
                model.zero_grad(set_to_none=True)
                hidden = model.group_hidden(features, tokens, anchors, slots=3)
                loss = F.cross_entropy(
                    model.scores(hidden)[:, 1:, :].reshape(-1, 32), targets.reshape(-1)
                )
                loss.backward()
                grads = {
                    n: p.grad.detach().clone()
                    for n, p in model.named_parameters()
                    if p.grad is not None
                }
                return hidden.detach().clone(), grads
            finally:
                gate0.recorded = None
                block0.context = orig_ctx0  # type: ignore[method-assign]
                block_last.context = orig_ctxl  # type: ignore[method-assign]

        sliced_out, sliced_grads = _run_with_spy(disable_slice=False)
        sliced_lens = dict(seen)
        full_out, full_grads = _run_with_spy(disable_slice=True)
        full_lens = dict(seen)

        # Runtime evidence: slicing executed in treatment (len=5) and was off in control (len=8)
        self.assertEqual(sliced_lens[0], 5)
        self.assertEqual(sliced_lens[model.geometry.layers - 1], 8)
        self.assertEqual(full_lens[0], 8)
        self.assertEqual(full_lens[model.geometry.layers - 1], 8)

        # Forward and backward parity across all parameters
        self.assertTrue(torch.allclose(sliced_out, full_out, atol=1e-5))
        self.assertEqual(set(sliced_grads), set(full_grads))
        self.assertGreater(len(sliced_grads), 0)
        for name in sorted(full_grads):
            self.assertTrue(
                torch.allclose(sliced_grads[name], full_grads[name], atol=1e-5),
                f"gradient mismatch for {name}",
            )

    def test_baseline_k_load_and_fusion_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=2)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=1)
            model = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)
            fc, fc_sha = load_fc(inputs.baseline, geometry=geom)
            self.assertTrue(torch.equal(model.fusion.operand, fc))
            self.assertEqual(fusion_identity(model.fusion.operand), fc_sha)
            bad = write_tiny_gguf(
                Path(tmp) / "bad.gguf",
                geom,
                {},
                inputs.mask,
                extra_meta={"dflash.target_layers": [0, 1]},
            )
            with self.assertRaises(ValueError):
                load_w1m(bad, inputs.baseline, inputs.vocabulary, geometry=geom)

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
            self.assertEqual(set(model.parameter_groups()), set(PLAIN_GROUPS))
            for block in model.blocks:
                assert isinstance(block, Layer)
                self.assertIsInstance(block.gate, FeedForwardTable)
            before = {
                k: p.detach().clone() for k, p in model.named_parameters() if k.endswith(".operand")
            }
            gen = torch.Generator().manual_seed(31)
            logits = model.forward(
                torch.randn((8, geom.taps * geom.hidden), generator=gen) * 0.1,
                (1, 2, 3, 4, 5, 6, 7, 8),
                anchor=2,
                slots=4,
            )
            opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(logits[1:], torch.tensor([4, 5, 6])).backward()
            opt.step()
            self.assertTrue(
                any(
                    not torch.equal(p.detach(), before[k])
                    for k, p in model.named_parameters()
                    if k in before
                )
            )
