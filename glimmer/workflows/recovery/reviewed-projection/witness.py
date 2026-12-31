from __future__ import annotations

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import upstream
from geometry import hf_mask, mask
from provenance import tensor_sha
from sealed_input import require
from torch.nn import functional as F


def rotate(x, c, s):
    left, right = x.chunk(2, dim=-1)
    return x * c + torch.cat((-right, left), dim=-1) * s


@contextmanager
def observe(model, schedule, embedding, noise, inclusive=False):
    schedule = list(schedule)
    record = dict(forwards=0, rotary=0, sdpa=0, mask_override=0, hidden=[])
    pos = expected = cos = sin = qk = None
    inv = (1 / (500000.0 ** (torch.arange(64, dtype=torch.float32) / 64))).to(noise.device)
    native_rope = upstream.apply_rotary_pos_emb
    native_sdpa = F.scaled_dot_product_attention

    def before(module, args, kwargs):
        nonlocal pos, expected, cos, sin
        a = schedule[record["forwards"]]
        require(
            kwargs["target_hidden"].shape[1] == a
            and kwargs.get("attention_mask") is None
            and kwargs.get("past_key_values") is None
            and torch.equal(kwargs["noise_embedding"][0, 0], embedding[a])
            and torch.equal(kwargs["noise_embedding"][0, 1:], noise.expand(15, -1)),
            "future context or noise",
        )
        if a != pos:
            pos = a
            absolute = torch.arange(a + 16, device=noise.device)
            angle = torch.outer(absolute.float(), inv).repeat(1, 2)
            cos, sin = angle.cos().bfloat16(), angle.sin().bfloat16()
            expected = mask(a, inclusive, noise.device)
        require(
            torch.equal(kwargs["position_ids"], torch.arange(a + 16, device=noise.device)[None]),
            "positions",
        )
        if inclusive:
            kwargs["attention_mask"] = hf_mask(a).to(noise.device)
            record["mask_override"] += 1
        record["forwards"] += 1
        return args, kwargs

    def rotary(q, k, c, s):
        nonlocal qk
        require(qk is None and torch.equal(c[0], cos) and torch.equal(s[0], sin), "absolute RoPE")
        qr, kr = native_rope(q, k, c, s)
        require(
            torch.equal(qr, rotate(q, cos[pos:], sin[pos:]))
            and torch.equal(kr, rotate(k, cos, sin)),
            "rotated Q/K",
        )
        qk = qr, kr
        record["rotary"] += 1
        return qr, kr

    def sdpa(q, k, v, **kwargs):
        nonlocal qk
        require(
            q.shape == (1, 32, 16, 128)
            and k.shape == v.shape == (1, 32, pos + 16, 128)
            and torch.equal(q, qk[0])
            and torch.equal(k[:, ::4], qk[1])
            and kwargs["is_causal"] is False
            and kwargs["dropout_p"] == 0.0
            and kwargs["attn_mask"].dtype == torch.bool
            and torch.equal(kwargs["attn_mask"], expected),
            "SDPA geometry or visibility",
        )
        qk = None
        record["sdpa"] += 1
        return native_sdpa(q, k, v, **kwargs)

    def after(module, args, output):
        require(record["sdpa"] == record["rotary"] == 5 * record["forwards"], "layer count")
        record["hidden"].append(tensor_sha(output))

    with ExitStack() as stack:
        stack.callback(model.register_forward_pre_hook(before, with_kwargs=True).remove)
        stack.callback(model.register_forward_hook(after).remove)
        stack.enter_context(patch.object(upstream, "apply_rotary_pos_emb", rotary))
        stack.enter_context(patch.object(F, "scaled_dot_product_attention", sdpa))
        yield record
    require(
        record["forwards"] == len(record["hidden"]) == len(schedule)
        and record["mask_override"] == len(schedule) * int(inclusive),
        "forward count",
    )
