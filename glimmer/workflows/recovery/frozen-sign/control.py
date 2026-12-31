from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from budget import V, budget, official
from probe import Tensors, synthetic
from torch.nn import functional as F
from trainer import dflash2_model as dm
from trainer.dflash2_trainer import DFlash2TrainConfig, DFlash2Trainer, SyntheticCorpus

from bitdraft.config import Optimization
from bitdraft.model.w1m import Projection
from bitdraft.train.dataset import Capture, Window

ROOT = Path(__file__).resolve().parent
TINY = replace(
    dm.DFlash2Geometry.tiny_synthetic(
        hidden=128,
        intermediate=384,
        layers=5,
        heads=4,
        kv_heads=2,
        head_dim=32,
        conv_group_size=16,
        selector_rank=16,
    ),
    logit_scale=0.0,
    final_logit_softcapping=0.0,
)
GROUPS = dict(scale=15, midpoint=15, gain=10, clip=10, norm=22)


class FixedDot(torch.autograd.Function):
    @staticmethod
    def forward(ctx, codes, signs, counter):
        assert signs.dtype == torch.int8 and not signs.requires_grad
        assert codes.dtype == torch.float32 and codes.size(-1) * 127 < 2**24
        ctx.save_for_backward(signs)
        ctx.counter = counter
        counter[0] += 1
        return F.linear(codes, signs.float())

    @staticmethod
    def backward(ctx, gradient):
        assert ctx.needs_input_grad == (True, False, False)
        (signs,) = ctx.saved_tensors
        ctx.counter[1] += 1
        return gradient @ signs.float(), None, None


class FixedProjection(Projection):
    def __init__(self, weight, bits, gain, clip):
        super().__init__(weight, bits, gain, clip)
        assert bits == 8 and weight.device.type == "cpu"
        signs = self.latent_sign.detach().ge(0).to(torch.int8).mul_(2).sub_(1)
        del self.latent_sign
        self.register_buffer("fixed_sign", signs)
        self.calls = [0, 0]

    def _project_quantized(self, codes, rounded, step, update=None):
        assert update is None
        dot = FixedDot.apply(codes, self.fixed_sign, self.calls)
        return (dot * self.scale.clamp_min(0)) * step + (
            codes.sum(-1, keepdim=True) * step
        ) * self.midpoint


class MeasuredControl(dm.DFlash2Control):
    def scores(self, hidden, *, apply_softcap=True):
        result = super().scores(hidden, apply_softcap=apply_softcap)
        self.chunks.append(list(result.shape))
        return result


def make_model(cfg, device, fixed):
    torch.manual_seed(31)
    vocab, mask = (V, dm.GLIMMER_MASK_TOKEN_ID) if cfg == official else (320, 317)
    weights = Tensors()
    weights.shapes = dm.dflash2_shapes(cfg, vocab)
    table = torch.zeros((), dtype=torch.bfloat16).expand(vocab, cfg.hidden)
    with patch.object(dm, "Projection", FixedProjection) if fixed else nullcontext():
        model = MeasuredControl(
            weights, table, table, mask, cfg, gate_up_bits=8, vocab_dtype=torch.bfloat16
        )
    assert dm.Projection is Projection
    model.chunks = []
    if not fixed:
        for _, proj in model.named_projections():
            proj.latent_sign.requires_grad_(False)
    model.to(device)
    model.tok_embd.normal_(0, 0.1)
    model.lm_head.normal_(0, cfg.hidden**-0.5)
    assert model.tok_embd.data_ptr() != model.lm_head.data_ptr()
    assert model.tok_embd.shape == model.lm_head.shape == (vocab, cfg.hidden)
    assert model.tok_embd.dtype == model.lm_head.dtype == torch.bfloat16
    assert cfg.logit_scale == cfg.final_logit_softcapping == 0
    assert len(set(map(id, model.blocks))) == cfg.layers == 5
    tensors = [*model.parameters(), *model.buffers()]
    assert all(t.device.type == device for t in tensors)
    assert len({t.untyped_storage().data_ptr() for t in tensors}) == len(tensors)
    for block in model.blocks:
        assert block.gate.log_gain is block.up.log_gain
        assert block.gate.log_clip is block.up.log_clip
    assert len(model.named_projections()) == 15
    for name, proj in model.named_projections():
        shape = (cfg.intermediate, cfg.hidden)
        matrix = proj.fixed_sign if fixed else proj.latent_sign
        assert matrix.shape == (shape[::-1] if name.endswith("down") else shape)
        assert proj.bits == 8 and not matrix.requires_grad
    with torch.no_grad():
        h = torch.randn(2, cfg.hidden, device=device)
        assert torch.equal(model.scores(h), F.linear(h.bfloat16(), model.lm_head).float())
    model.chunks.clear()
    return model


def make_trainer(model, steps):
    cfg = model.geometry
    if cfg == official:
        corpus = synthetic(cfg, 16, None)
        rows = 128
    else:
        gen = torch.Generator().manual_seed(43)
        tokens = tuple(torch.randint(1, model.mask, (56,), generator=gen).tolist())
        windows = tuple(Window(a, tokens[a + 1 : a + cfg.slots]) for a in range(44, 49))
        features = torch.randn(56, cfg.hidden * cfg.taps, generator=gen).bfloat16()
        capture = Capture("synthetic-tiny", tokens, features, windows, False)
        corpus = SyntheticCorpus("tiny", ((capture, windows, None),), slots=cfg.slots)
        rows = 13
    config = DFlash2TrainConfig(
        ROOT,
        updates=steps,
        slots=cfg.slots,
        head_rows=rows,
        optimization=Optimization(latent_multiple=None),
        telemetry=False,
        binary_update="reference",
    )
    return DFlash2Trainer(model, corpus, config)


def signatures(model):
    result = {}
    for name, proj in model.named_projections():
        signs = proj.fixed_sign
        assert signs.dtype == torch.int8 and not signs.requires_grad and signs.grad is None
        array = signs.cpu().numpy()
        assert array.min() == -1 and array.max() == 1 and array.all()
        result[name] = sha256(array).hexdigest()
    assert len(set(result.values())) == len(result) == 15
    return result


def account():
    original = budget(official)
    train = original["trainable"].copy()
    signs = train.pop("sign") // 4
    parameters = sum(train.values())
    return dict(
        frozen=original["persistent"]["frozen"],
        signs=signs,
        parameters=parameters,
        gradients=parameters,
        moments=2 * parameters,
        steps=sum(GROUPS.values()) * 4,
    )


def snapshot(model):
    return {
        name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad
    }


def inspect_update(trainer, initial, before):
    model, opt = trainer.model, trainer.optimizer
    trainer.verify_frozen()
    trainer.verify_finite()
    after = signatures(model)
    assert before == after
    params = dict(model.named_parameters())
    assert params.keys() == initial.keys() and len(params) == sum(GROUPS.values())
    assert set(opt.state) == set(params.values()) and len(opt.param_groups) == len(GROUPS)
    assert set(opt.state).isdisjoint(model.buffers())
    assert all(
        p.requires_grad and p.grad is not None and p.dtype == p.grad.dtype == torch.float32
        for p in params.values()
    )
    assert all(
        p.device == t.device and t.dtype == torch.float32
        for p, s in opt.state.items()
        for t in s.values()
    )
    assert all(
        s.keys() == {"step", "exp_avg", "exp_avg_sq"}
        and s["step"].item() == trainer.updates
        and s["exp_avg"].shape == s["exp_avg_sq"].shape == p.shape
        for p, s in opt.state.items()
    )
    names = {p: name for name, p in params.items()}
    groups = {}
    for group in opt.param_groups:
        key, values = group["name"], group["params"]
        assert group["fused"] and group["weight_decay"] == 0
        assert len(set(values)) == len(values) == GROUPS[key]
        changed = {}
        for p in values:
            name = names[p]
            assert name.endswith({"clip": "log_clip", "gain": "log_gain"}.get(key, key))
            assert torch.isfinite(p.grad).all() and p.grad.count_nonzero() > 0
            assert all(
                torch.isfinite(opt.state[p][k]).all() and opt.state[p][k].count_nonzero() > 0
                for k in ("exp_avg", "exp_avg_sq")
            )
            changed[name] = int(torch.count_nonzero(p.detach().cpu() != initial[name]))
            assert changed[name] > 0, name
        groups[key] = dict(scalars=sum(t.numel() for t in values), lr=group["lr"], changed=changed)
    assert set(groups) == set(GROUPS)
    assert {name for g in groups.values() for name in g["changed"]} == set(params)
    signs = sum(p.fixed_sign.nbytes for _, p in model.named_projections())
    frozen, trained = model.resident_bytes()
    live = dict(
        frozen=frozen - signs,
        signs=signs,
        parameters=trained,
        gradients=sum(p.grad.nbytes for p in params.values()),
        moments=sum(s[k].nbytes for s in opt.state.values() for k in ("exp_avg", "exp_avg_sq")),
        steps=sum(s["step"].nbytes for s in opt.state.values()),
    )
    if model.geometry == official:
        assert live == account()
    return dict(
        live=live,
        groups=groups,
        before=before,
        after=after,
        sign_gradients=0,
        sign_states=0,
        optimizer_states=len(opt.state),
    )


def tiny(device):
    compact = make_model(TINY, device, True)
    reference = make_model(TINY, device, False)
    for (_, cp), (_, rp) in zip(
        compact.named_projections(), reference.named_projections(), strict=True
    ):
        assert type(rp) is Projection and not hasattr(rp, "fixed_sign")
        assert torch.equal(cp.fixed_sign, torch.where(rp.latent_sign >= 0, 1, -1))
    assert all(
        torch.equal(t, dict(reference.named_buffers())[n])
        for n, t in compact.named_buffers()
        if not n.endswith(".fixed_sign")
    )
    with torch.no_grad():
        for n, p in compact.named_parameters():
            if n.endswith(("midpoint", "log_gain", "log_clip")):
                p.uniform_(-0.025, 0.025)
                dict(reference.named_parameters())[n].copy_(p)
    a, b = (make_trainer(m, 2) for m in (compact, reference))
    initial, before = snapshot(compact), signatures(compact)
    cap, windows, _ = a.corpus.sample(0)
    anchors = tuple(w.anchor for w in windows)
    diffs = {}

    def compare(name, u, v):
        diffs[name] = (u.detach() - v.detach()).abs().max().item()
        torch.testing.assert_close(u, v, rtol=0, atol=0, msg=name)

    def forward(m):
        h = m.group_hidden(cap.features, cap.tokens, anchors)
        return h, m.scores(h)

    with torch.no_grad():
        ah, al = forward(compact)
        bh, bl = forward(reference)
        compare("hidden", ah, bh)
        compare("logits", al, bl)
    compare("loss", a.group_loss(cap, windows, TINY.slots), b.group_loss(cap, windows, TINY.slots))
    refs = dict(reference.named_parameters())
    assert initial.keys() == snapshot(reference).keys()
    for n, p in compact.named_parameters():
        compare("grad." + n, p.grad, refs[n].grad)
        assert torch.count_nonzero(p.grad) > 0
    assert all(p.latent_sign.grad is None for _, p in reference.named_projections())
    for _ in range(2):
        assert a.step() == b.step()
    for n, p in compact.named_parameters():
        compare("updated." + n, p, refs[n])
    assert all(
        p.latent_sign.grad is None and p.latent_sign not in b.optimizer.state
        for _, p in reference.named_projections()
    )
    assert all(p.calls == [4, 3] for _, p in compact.named_projections())
    audit = inspect_update(a, initial, before)
    compact.blocks[0].gate.fixed_sign[0, 0].neg_()
    try:
        a.step()
    except ValueError as exc:
        assert "buffer mutated" in str(exc)
    else:
        raise AssertionError("sign mutation went undetected")
    assert a.updates == 2
    return dict(
        device=device,
        geometry=TINY.to_dict(),
        max_abs=diffs,
        audit=audit,
        mutation_rejected=True,
        projections=15,
        per_projection_calls=[4, 3],
    )
