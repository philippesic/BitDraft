import time
from statistics import median

import pilot
import torch
import triton
import triton.language as tl


@triton.jit
def _code(q):
    m = q & 7
    mag = tl.where(m == 0, 0, tl.where(m == 1, 16128, 16128 + (m << 6)))
    return (mag | ((q & 8) << 12)).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)


@triton.jit
def _pairs(W, S, G, Y, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    b = tl.load(W + i).to(tl.int32)
    scale = tl.load(S + i // 8).to(tl.float32)
    g = tl.load(G)
    a = (_code(b) * scale * g).to(tl.bfloat16)
    c = (_code(b >> 4) * scale * g).to(tl.bfloat16)
    tl.store(
        Y + tl.program_id(0) * 2 * B + tl.arange(0, 2 * B), tl.reshape(tl.join(a, c), (2 * B,))
    )


def pairs(w, s, g):
    out = torch.empty((len(w), w.shape[1] * 2), device=w.device, dtype=torch.bfloat16)
    assert w.numel() % 512 == 0
    _pairs[(w.numel() // 512,)](w, s, g, out, 512)
    return out


def linear(layer, x, size, expand):
    parts = [
        torch.nn.functional.linear(x, expand(w, s, layer.g))
        for w, s in zip(layer.w.split(size), layer.s.split(size), strict=True)
    ]
    return torch.cat(parts, -1) if len(parts) > 1 else parts[0]


def micro(net, head):
    for layer in (head, net.layers[0].self_attn.q_proj, net.layers[0].self_attn.o_proj):
        x = torch.randn(1, 1, layer.w.shape[1] * 2, device="cuda", dtype=torch.bfloat16)
        ref = layer(x)
        iters = 3 if layer is head else 48
        for expand in (pilot.expand, pairs):
            for size in (20480, 4096, 3072, 2048, 1536, 1024):
                if len(layer.w) <= size and size != 20480:
                    continue
                y = linear(layer, x, size, expand)
                errs = (y.view(torch.int16) != ref.view(torch.int16)).sum().item()
                times = []
                for _ in range(3):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    for _ in range(iters):
                        linear(layer, x, size, expand)
                    torch.cuda.synchronize()
                    times.append((time.perf_counter() - start) * 1000 / iters)
                print(
                    "micro",
                    layer.key,
                    expand.__name__,
                    size,
                    "mismatches",
                    errs,
                    "ms",
                    round(median(times), 4),
                )


def kernel_names(net, head):
    layers = [
        head,
        net.layers[0].self_attn.q_proj,
        net.layers[0].self_attn.k_proj,
        net.layers[0].self_attn.o_proj,
    ]
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        for layer in layers:
            x = torch.randn(1, 1, layer.w.shape[1] * 2, device="cuda", dtype=torch.bfloat16)
            layer(x)
        torch.cuda.synchronize()
    for event in prof.key_averages():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            print("cuda", event.count, round(event.self_device_time_total, 2), event.key[:260])
