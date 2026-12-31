import torch as t


def quant_ref(x, g):
    blocks = x.float().view(-1, 16)
    scale = (blocks.abs().amax(-1, keepdim=True) / (6 * g)).clamp(2**-9, 448).to(
        t.float8_e4m3fn
    ).float() * g
    a = blocks.abs() / scale
    cuts = t.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=x.device)
    lut = t.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device)
    idx = t.bucketize(a, cuts)
    idx += ((idx % 2 == 1) & (a == cuts[idx.clamp_max(6)])).long()
    return (lut[idx] * scale).copysign_(blocks).view_as(x).to(x.dtype)


def audit(net, head, expand, ref_expand, quant, log):
    n = 0
    t.manual_seed(2026)
    for layer in [*net.modules(), head]:
        if not hasattr(layer, "act") or not hasattr(layer, "w"):
            continue
        n += 1
        w, s = layer.w, layer.s
        i = [0, len(w) // 2, len(w) - 1]
        w, s = w[i].cuda(), s.view(t.uint8)[i].view(t.float8_e4m3fn).cuda()
        assert t.equal(expand(w, s, layer.g), ref_expand(w, s, layer.g)), layer.key
        if layer.act is not None:
            x = t.randn(1, 1, w.shape[1] * 2, device="cuda", dtype=t.bfloat16)
            assert t.equal(quant(x, layer.act), quant_ref(x, layer.act))
    assert n == 417
    log("checked 3 rows x", n, "matrices and 156 input quantizers")


def scheduled(net, head, stream, prompt, answer, captured, steps, taps, logits, log):
    cache = None
    pieces = []
    outputs = []
    for step, ids in enumerate([stream[:prompt]] + [[v] for v in stream[prompt:]]):
        r = net(
            input_ids=t.tensor([ids], device="cuda"),
            cache=cache,
            use_cache=True,
            output_hidden_states=True,
        )
        cache = r.cache
        pieces.append(t.cat([r.hidden_states[i + 1] for i in taps], -1)[0].cpu())
        if step < len(steps):
            outputs.append(logits(head, r.last_hidden_state[:, -1:]).cpu())
    reference = t.cat(pieces)
    predicted = t.cat(outputs, 1)
    matches = int((predicted.argmax(-1)[0] == t.tensor(answer)).sum())
    log(
        "matching schedule greedy",
        matches,
        "of",
        len(answer),
        "exact logits",
        t.equal(t.cat(steps, 1), predicted),
        "exact features",
        t.equal(captured, reference),
        "elements",
        reference.numel(),
    )
    assert (
        matches == len(answer)
        and t.equal(captured, reference)
        and t.equal(t.cat(steps, 1), predicted)
    )


def verify_mlp(net, ref_expand, log):
    import native

    errors = []
    t.manual_seed(2027)
    for layer in net.modules():
        if getattr(layer, "act", None) is None:
            continue
        x = t.randn(1, layer.w.shape[1] * 2, device="cuda", dtype=t.bfloat16)
        q, s = native.pack(x, layer.act)
        one = t.ones_like(layer.act)
        vals = ref_expand(q[:1], s[:1], one).float()
        scale = s[:1].float()[..., None]
        reconstructed = (vals.view(1, -1, 16) / scale * (scale * layer.act)).flatten(1).bfloat16()
        assert t.equal(reconstructed, quant_ref(x, layer.act)), layer.key
        layer.sw = native.blocked(layer.s)
        result = native.apply(x, layer)
        del layer.sw
        w = ref_expand(layer.w[:128], layer.s[:128], one).float()
        expected = ((vals @ w.T) * layer.act * layer.g).bfloat16()
        errors.append((result[:, :128].float() - expected.float()).norm() / expected.float().norm())
    err = t.stack(errors)
    log(
        "native W4A4 B1 vs fp32",
        len(err),
        "x 128 outputs mean/max rel_l2",
        float(err.mean()),
        float(err.max()),
    )
    assert len(err) == 156 and err.max() < 0.003


def norm_check(fused, restored, fc, source, captured, ref_expand, compare):
    from transformers.models.muse_glimmer_assistant.modeling_muse_glimmer_assistant import (
        MuseGlimmerAssistantRMSNorm,
    )

    reference = t.nn.functional.linear(
        captured.cuda(), ref_expand(fc.w[:128], fc.s[:128], fc.g)
    ).cpu()
    compare("FC first 128 channels", fused[:, :128], reference)
    norm = MuseGlimmerAssistantRMSNorm(6656, eps=1e-5)
    norm.weight = t.nn.Parameter(source.get_tensor("hidden_norm.weight"), False)
    compare("after assistant norm", norm(restored.to(t.bfloat16)), norm(fused))


def dense_reference(
    net,
    head,
    ids,
    taps,
    logits,
    compare,
    ref_expand,
    log,
    baseline,
    features,
    stream,
    answer,
    steps,
):
    from types import MethodType
    import native

    def forward(layer, x):
        parts = []
        partial = []
        if layer.act is not None:
            blocks = x.float().view(-1, 16)
            s = (
                (blocks.abs().amax(-1, keepdim=True) / (6 * layer.act))
                .clamp(2**-9, 448)
                .to(t.float8_e4m3fn)
                .float()
            )
            v = blocks.abs() / (s * layer.act)
            cut = t.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=x.device)
            bins = t.bucketize(v, cut)
            bins += ((bins % 2 == 1) & (v == cut[bins.clamp_max(6)])).long()
            codes = t.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device)[bins]
            if mode == "matched":
                q = (bins.byte() | ((blocks < 0).byte() << 3)).view(x.shape[1], -1)
                q = q[:, ::2] | (q[:, 1::2] << 4)
                pad = (-x.shape[1]) % 128
                q = t.nn.functional.pad(q, (0, 0, 0, pad))
                sf = t.nn.functional.pad(s.view(x.shape[1], -1).float(), (0, 0, 0, pad)).to(
                    t.float8_e4m3fn
                )
                return native.mm(q, layer.w, sf, layer.sw, layer.act, layer.g)[
                    : x.shape[1]
                ].unsqueeze(0)
            activation = (codes.copysign_(blocks) * s).view_as(x)
            scale = (
                layer.sw.view(len(layer.w) // 128, -1, 32, 4, 4)
                .permute(0, 3, 2, 1, 4)
                .reshape(len(layer.w), -1)
            )
        else:
            scale = layer.s
        for w, s in zip(layer.w.split(512), scale.split(512)):
            if layer.act is None:
                parts.append(ref_expand(w.cuda(), s.cuda(), layer.g))
                if len(parts) == 40:
                    partial.append(t.nn.functional.linear(x, t.cat(parts)))
                    parts = []
            else:
                weights = ref_expand(w, s, t.ones_like(layer.g)).float()
                parts.append(((activation @ weights.T) * (layer.g * layer.act)).to(t.bfloat16))
        if layer.act is None:
            if parts:
                partial.append(t.nn.functional.linear(x, t.cat(parts)))
            return t.cat(partial, -1)
        return t.cat(parts, -1)

    for layer in [*net.modules(), head]:
        if hasattr(layer, "w") and hasattr(layer, "act"):
            layer.forward = MethodType(forward, layer)
    for mode in ["matched", "fp32"]:
        log("projection control", mode)
        r = net(
            input_ids=t.tensor([ids], device="cuda"), use_cache=False, output_hidden_states=True
        )
        dense = t.cat([r.hidden_states[i + 1] for i in taps], -1)[0].cpu()
        ref = logits(head, r.last_hidden_state[:, -1:]).cpu()
        compare("torch lookup " + mode + " vs native prompt taps", features[: len(ids)], dense)
        compare("torch lookup " + mode + " vs native first logits", baseline, ref)
        log(
            "control first tokens",
            int(baseline.argmax()),
            int(ref.argmax()),
            "exact taps",
            t.equal(features[: len(ids)], dense),
            "exact logits",
            t.equal(baseline, ref),
        )
        if mode == "matched":
            assert t.equal(features[: len(ids)], dense) and t.equal(baseline, ref)
            log("Torch unpack and independent activation pack replay")
            scheduled(net, head, stream, len(ids), answer, features, steps, taps, logits, log)
