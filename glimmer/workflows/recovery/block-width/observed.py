from collections import Counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import upstream
from fixtures_width import visibility
from sealed_input import require
from torch.nn import functional as F
from witness import rotate


@contextmanager
def watch(model, head, inputs, emb, mask):
    native_rot = upstream.apply_rotary_pos_emb
    native_sdpa = F.scaled_dot_product_attention
    inv = (1 / (500000.0 ** (torch.arange(64, dtype=torch.float32) / 64))).cuda()
    state = {}
    counts = {}

    def begin(arm, a, w, keep):
        pos = torch.arange(a + w, device=mask.device)
        angles = torch.outer(pos.float(), inv).repeat(1, 2)
        state.update(
            arm=arm,
            a=a,
            w=w,
            keep=keep,
            pos=pos,
            cos=angles.cos().bfloat16(),
            sin=angles.sin().bfloat16(),
            visible=visibility(a, w, keep, mask.device),
            qk=None,
            counter=counts.setdefault(f"{w}/{keep}", Counter()),
        )
        return pos[None], state["visible"].clone() if keep < w else None

    def before(module, args, kw):
        a, w = state["a"], state["w"]
        override = kw.get("attention_mask")
        require(
            torch.equal(kw["position_ids"], state["pos"][None])
            and torch.equal(kw["target_hidden"], inputs[state["arm"] : state["arm"] + 1, :a])
            and torch.equal(kw["noise_embedding"][0, 0], emb[a])
            and torch.equal(kw["noise_embedding"][0, 1:], mask.expand(w - 1, -1))
            and kw.get("past_key_values") is None
            and (override is None) == (state["keep"] == w),
            "inputs",
        )
        c = state["counter"]
        c["forward"] += 1
        c["override"] += int(override is not None)
        c["query_slots"] += w
        c["key_slots"] += a + w

    def rotary(q, k, c, s):
        a = state["a"]
        cos, sin = state["cos"], state["sin"]
        require(state["qk"] is None and torch.equal(c[0], cos) and torch.equal(s[0], sin), "angles")
        qr, kr = native_rot(q, k, c, s)
        require(
            torch.equal(qr, rotate(q, cos[a:], sin[a:])) and torch.equal(kr, rotate(k, cos, sin)),
            "rope",
        )
        state["qk"] = qr, kr
        state["counter"]["rope"] += 1
        return qr, kr

    def sdpa(q, k, v, **kw):
        a, w = state["a"], state["w"]
        qr, kr = state["qk"]
        require(
            q.shape == (1, 32, w, 128)
            and k.shape == v.shape == (1, 32, a + w, 128)
            and torch.equal(q, qr)
            and torch.equal(k[:, ::4], kr)
            and kw["is_causal"] is False
            and kw["dropout_p"] == 0.0
            and kw["attn_mask"].dtype == torch.bool
            and torch.equal(kw["attn_mask"], state["visible"]),
            "SDPA geometry",
        )
        state["qk"] = None
        state["counter"]["sdpa"] += 1
        return native_sdpa(q, k, v, **kw)

    def after(module, args, y):
        c = state["counter"]
        require(
            c["rope"] == c["sdpa"] == 5 * c["forward"]
            and c["conv"] == 10 * c["forward"]
            and c["fc_bypass"] == c["norm"] == c["forward"]
            and y.shape == (1, state["w"], 6656),
            "dispatch",
        )

    def scored(label, d):
        state["counter"] = counts.setdefault(label, Counter())
        state["d"] = d
        state["logits"] = []

    def head_hook(module, args, y):
        require(y.shape == (1, state["d"], 202048), "head shape")
        state["logits"].append(y)
        state["counter"]["head"] += 1

    def select(module, args, y):
        require(y.shape == (1, state["d"], 256), "selector shape")
        state["counter"]["selector"] += 1

    with ExitStack() as stack:
        stack.callback(model.register_forward_pre_hook(before, with_kwargs=True).remove)
        stack.callback(model.register_forward_hook(after).remove)
        stack.callback(head.register_forward_hook(head_hook).remove)
        stack.callback(
            model.candidate_selector.hidden_projection.register_forward_hook(select).remove
        )
        for name, mod in [
            ("fc_bypass", model.fc),
            ("norm", model.hidden_norm),
            *(
                ("conv", m.kernel_projection)
                for layer in model.layers
                for m in (layer.attention_conv, layer.mlp_conv)
            ),
        ]:
            stack.callback(
                mod.register_forward_hook(
                    lambda m, x, y, key=name: state["counter"].update([key])
                ).remove
            )
        stack.enter_context(patch.object(upstream, "apply_rotary_pos_emb", rotary))
        stack.enter_context(patch.object(F, "scaled_dot_product_attention", sdpa))
        yield begin, scored, state, counts
