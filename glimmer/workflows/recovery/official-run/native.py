import torch as t
import torch.nn.functional as F
from torch.nn.functional import ScalingType as Scale, SwizzleType as Swizzle


def blocked(s):
    m, k = s.shape
    assert m % 128 == k % 4 == 0
    return s.view(m // 128, 4, 32, k // 4, 4).permute(0, 3, 2, 1, 4).contiguous().flatten()


def pack(x, g):
    x = x.flatten(0, -2).float()
    x = F.pad(x, (0, 0, 0, (-len(x)) % 128))
    v = x.view(len(x), -1, 16)
    s = (v.abs().amax(-1) / (6 * g)).clamp(2**-9, 448).to(t.float8_e4m3fn)
    a = v.abs() / (s.float() * g).unsqueeze(-1)
    q = (
        (a > 0.25).byte()
        + (a >= 0.75).byte()
        + (a > 1.25).byte()
        + (a >= 1.75).byte()
        + (a > 2.5).byte()
        + (a >= 3.5).byte()
        + (a > 5.0).byte()
    ) | ((v < 0).byte() << 3)
    w = (q[..., ::2] | (q[..., 1::2] << 4)).flatten(1)
    return w, s


def mm(x, w, sa, sw, ga, gw):
    recipe = [Scale.BlockWise1x16, Scale.TensorWise]
    layout = [Swizzle.SWIZZLE_32_4_4, Swizzle.NO_SWIZZLE]
    return F.scaled_mm(
        x.view(t.float4_e2m1fn_x2),
        w.view(t.float4_e2m1fn_x2).t(),
        [blocked(sa), ga.reshape(1)],
        recipe,
        [sw, gw.reshape(1)],
        recipe,
        layout,
        layout,
        output_dtype=t.bfloat16,
    )


def apply(x, layer):
    q, s = pack(x, layer.act)
    y = mm(q, layer.w, s, layer.sw, layer.act, layer.g)
    return y[: x.numel() // x.size(-1)].view(*x.shape[:-1], -1)


def test(layer, compare, ref_expand, quant):
    t.manual_seed(129)
    for m in [1, 148]:
        x = t.randn(m, layer.w.shape[1] * 2, device="cuda", dtype=t.bfloat16)
        q, s = pack(x, layer.act)
        compare("rounded reconstruction", ref_expand(q, s, layer.act)[:m], quant(x, layer.act))
        blocks = x.float().view(m, -1, 16)
        scale = s[:m].float().unsqueeze(-1) * layer.act
        reconstructed = (
            (ref_expand(q, s, t.ones_like(layer.act))[:m].float().view_as(blocks) * layer.act)
            .flatten(1)
            .to(x.dtype)
        )
        assert t.equal(reconstructed, ref_expand(q, s, layer.act)[:m])
        exact = (
            (
                ref_expand(q, s, t.ones_like(layer.act))[:m].float().view_as(blocks)
                / s[:m].float().unsqueeze(-1)
                * scale
            )
            .flatten(1)
            .to(x.dtype)
        )
        assert t.equal(exact, quant(x, layer.act))
        y = apply(x, layer)
        w = ref_expand(layer.w[:256], layer.s[:256], t.ones_like(layer.g))
        a = ref_expand(q, s, t.ones_like(layer.g))[:m]
        ref = (a.float() @ w.float().T * layer.act * layer.g).bfloat16()
        compare("native fp4 vs fp32", y[:, :256], ref)
        assert (y[:, :256].float() - ref.float()).norm() < 0.001 * ref.float().norm()
