from __future__ import annotations

import torch
import upstream
from alignment import hf_check
from sealed_input import require
from transformers import MuseGlimmerAssistantConfig
from transformers.cache_utils import DFlashCache
from transformers.masking_utils import create_bidirectional_sliding_window_mask


def mask(a, inclusive=False, device="cpu"):
    first = torch.arange(a, a + 16, device=device) - (2048 if inclusive else 2047)
    return (torch.arange(a + 16, device=device)[None, :] >= first[:, None])[None, None]


def hf_mask(a):
    cfg = MuseGlimmerAssistantConfig()
    cfg._attn_implementation = "sdpa"
    cache = DFlashCache(config=cfg)
    cache.set_previous_accepted_tokens(a)
    return create_bidirectional_sliding_window_mask(
        config=cfg,
        inputs_embeds=torch.empty((1, 16, 1)),
        attention_mask=None,
        cache=cache,
        allow_is_bidirectional_skip=False,
    )


def check_mask(a):
    q = torch.empty((1, 32, 16, 1))
    k = torch.empty((1, 8, a + 16, 1))
    primary = upstream._attention_mask(q, k, is_causal=False, sliding_window=2048)
    other = hf_mask(a)
    require(torch.equal(primary, mask(a)) and torch.equal(other, mask(a, True)), "local masks")
    return int((primary != other).sum())


def tails(ex):
    return [4080, 4094] if len(ex.tokens) == 4096 and ex.meta["prompt"] <= 4080 else []


def alignment(ex):
    anchors = [*ex.anchors, *tails(ex)]
    diff = 0
    for a in anchors:
        hf_check(
            ex.raw,
            ex.tokens,
            a,
            torch.tensor([[int(ex.tokens[a])] + [201818] * 15]),
            torch.arange(a + 16)[None],
        )
        diff += check_mask(a)
    return dict(
        first=anchors[0],
        last=ex.anchors[-1],
        tail_probes=tails(ex),
        checks=len(anchors),
        boundary_cells=diff,
    )
