from functools import partial
from types import MethodType

import torch
import triton
import triton.language as tl

import native


@triton.jit
def _pack(X, G, Q, S, M, K: tl.constexpr, B: tl.constexpr):
    group = tl.program_id(0) * B + tl.arange(0, B)
    col = group % (K // 16)
    row = group // (K // 16)
    ix = group[:, None] * 16 + tl.arange(0, 16)[None, :]
    v = tl.load(X + ix, row[:, None] < M, 0.0).to(tl.float32)
    g = tl.load(G)
    scale = tl.div_rn(tl.max(tl.abs(v), 1), 6.0 * g)
    s = tl.clamp(scale, 0.001953125, 448.0).to(tl.float8e4nv)
    sw = (
        ((row // 128 * (K // 64) + col // 4) * 32 + row % 32) * 16 + (row % 128 // 32) * 4 + col % 4
    )
    tl.store(S + sw, s)
    a = tl.div_rn(tl.abs(v), (s.to(tl.float32) * g)[:, None])
    q = (
        (a > 0.25).to(tl.int32)
        + (a >= 0.75).to(tl.int32)
        + (a > 1.25).to(tl.int32)
        + (a >= 1.75).to(tl.int32)
        + (a > 2.5).to(tl.int32)
        + (a >= 3.5).to(tl.int32)
        + (a > 5.0).to(tl.int32)
    ) | ((v < 0).to(tl.int32) << 3)
    low, high = tl.split(tl.reshape(q, (B, 8, 2)))
    tl.store(Q + group[:, None] * 8 + tl.arange(0, 8)[None, :], low | (high << 4))


def pack(x, g):
    k = x.shape[-1]
    m = x.numel() // k
    padded = triton.cdiv(m, 128) * 128
    assert k % 64 == 0 and x.is_contiguous()
    q = torch.empty((padded, k // 2), device=x.device, dtype=torch.uint8)
    s = torch.empty(padded * k // 16, device=x.device, dtype=torch.float8_e4m3fn)
    _pack[(s.numel() // 64,)](x, g, q, s, m, k, 64)
    return q, s


def mlp(layer, x, *, counts):
    counts[layer.key] += 1
    counts["a4"] += 1
    counts["fast_pack"] += 1
    q, s = pack(x, layer.act)
    recipe = [native.Scale.BlockWise1x16, native.Scale.TensorWise]
    layout = [native.Swizzle.SWIZZLE_32_4_4, native.Swizzle.NO_SWIZZLE]
    y = torch.nn.functional.scaled_mm(
        q.view(torch.float4_e2m1fn_x2),
        layer.w.view(torch.float4_e2m1fn_x2).t(),
        [s, layer.act.reshape(1)],
        recipe,
        [layer.sw, layer.g.reshape(1)],
        recipe,
        layout,
        layout,
        output_dtype=torch.bfloat16,
    )
    return y[: x.numel() // x.size(-1)].view(*x.shape[:-1], -1)


def enable(net, head, pilot, *, fast_pack=True, gpu=True):
    if gpu:
        head.w, head.s = head.w.cuda(), head.s.cuda()
    if fast_pack:
        for layer in net.modules():
            if isinstance(layer, pilot.Packed) and layer.act is not None:
                assert hasattr(layer, "sw")
                layer.forward = MethodType(partial(mlp, counts=pilot.counts), layer)


def _head(layer, x, *, pilot, rows):
    if x.numel() != x.shape[-1]:
        return type(layer).forward(layer, x)
    pilot.counts[layer.key] += 1
    pilot.counts["tiled_head"] += 1
    return torch.cat(
        [
            torch.nn.functional.linear(x, pilot.expand(w, s, layer.g))
            for w, s in zip(layer.w.split(rows), layer.s.split(rows), strict=True)
        ],
        -1,
    )


def tile(head, pilot, rows=3072):
    head.forward = MethodType(partial(_head, pilot=pilot, rows=rows), head)


class DeferredHead:
    def __init__(self, head, pilot, cpu, limit):
        self.head = head
        self.cpu = cpu
        self.limit = limit
        self.pilot = pilot

    def before_model(self, module, args, kwargs):
        ids = kwargs.get("input_ids")
        if ids is None and args:
            ids = args[0]
        if ids is not None and ids.shape[-1] > self.limit:
            self.head.w, self.head.s = self.cpu
            self.pilot.counts["deferred"] += 1

    def before_head(self, module, args):
        if not module.w.is_cuda:
            module.w, module.s = module.w.cuda(), module.s.cuda()
            self.pilot.counts["restored"] += 1


def defer(net, head, pilot, cpu, limit=2048):
    state = DeferredHead(head, pilot, cpu, limit)
    return (
        net.register_forward_pre_hook(state.before_model, with_kwargs=True),
        head.register_forward_pre_hook(state.before_head),
    )


def install(net, head, pilot, *, tiled=True, defer_above=2048):
    if not (head.w.device.type == head.s.device.type == "cpu"):
        raise ValueError("Install once on the original CPU head")
    cpu = head.w, head.s
    enable(net, head, pilot)
    if tiled:
        tile(head, pilot)
    defer(net, head, pilot, cpu, defer_above)
    return net, head


def load(pilot, **kwargs):
    safe_open = pilot.safe_open
    try:
        pilot.safe_open = partial(safe_open, backend="pread")
        net, head = pilot.load()
    finally:
        pilot.safe_open = safe_open
    for layer in net.modules():
        if isinstance(layer, pilot.Packed) and layer.act is not None:
            layer.sw = native.blocked(layer.s)
            del layer.s
    return install(net, head, pilot, **kwargs)
