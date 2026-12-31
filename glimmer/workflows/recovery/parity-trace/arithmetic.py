import ctypes as ct
from pathlib import Path

import torch
import torch.nn.functional as F

lib = ct.CDLL(str(Path(__file__).with_name("libarithmetic.so")))


calls = 0
for fn in ("bf16_dot", "grouped_dot", "rotate", "softmax", "silu", "softcap", "rms"):
    getattr(lib, fn).restype = None


def ptr(x, dtype=torch.float32):
    assert x.is_contiguous() and x.dtype == dtype and x.device.type == "cpu"
    return ct.c_void_p(x.data_ptr())


def linear(x, w):
    x = x.bfloat16().contiguous()
    n, k = x.shape
    m = len(w)
    assert n <= 16 and k % 32 == 0 and w.shape == (m, k) and w.dtype == torch.bfloat16
    out = torch.empty(n, m)
    global calls
    lib.bf16_dot(ptr(x, torch.bfloat16), ptr(w, torch.bfloat16), ptr(out), n, m, k)
    calls += 1
    return out


def grouped(x, w, lanes=1):
    h, n, k = x.shape
    g, m, width = w.shape
    assert lanes in (1, 4)
    assert k == width and k % 16 == 0 and h % g == 0 and x.dtype == w.dtype == torch.float32
    x, w = x.contiguous(), w.contiguous()
    out = torch.empty(h, n, m)
    lib.grouped_dot(ptr(x), ptr(w), ptr(out), h, h // g, n, m, k, lanes)
    return out


def rotate(x, start, base):
    out = x.contiguous().clone()
    lib.rotate(ptr(out), *out.shape, start, ct.c_float(base))
    return out


def softmax(x, width):
    out = F.pad(x, (0, (-x.shape[-1]) % 16), value=-torch.inf)
    lib.softmax(ptr(out), out.numel() // out.shape[-1], out.shape[-1], width)
    return out[..., : x.shape[-1]]


def silu(x):
    out = x.clone()
    lib.silu(ptr(out), out.numel())
    return out


def softcap(x, cfg):
    out = x.clone()
    lib.softcap(
        ptr(out), out.numel(), ct.c_float(cfg.logit_scale), ct.c_float(cfg.final_logit_softcapping)
    )
    return out


def rms(x, eps):
    out = x.contiguous().clone()
    lib.rms(ptr(out), out.numel() // out.shape[-1], out.shape[-1], ct.c_float(eps))
    return out
