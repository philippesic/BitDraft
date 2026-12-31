from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from alignment import hf_check, selector_check
from cpu import ORIGINAL_PIN, Q4_PIN, baseline, original
from diagnose import check_raw, rel
from glimmer_writer.codec import decode_fused_int8_g128, encode_fused_int8_g128
from inputs_screen import ACCEPT, BINDING, HERE, Example, examples
from provenance import FUSED, tensor_sha
from scoring import ARMS, paired, reference_check, score
from sealed_input import require
from torch import nn

from assets import BF, digest, load, log, packages
from bitdraft.model.weights import fusion_identity


def roundtrip(x):
    n, d = x.shape
    payload = encode_fused_int8_g128(x.float().numpy(), np.ones(d, np.float32))
    decoded = decode_fused_int8_g128(payload, expected_tokens=n, expected_hidden=d)
    require(torch.isfinite(decoded).all() and decoded.dtype == torch.float16, "codec output")
    return decoded, dict(
        bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        source_bytes=x.nbytes,
        decoded_rel_l2=rel(decoded, x),
        bf16_rel_l2=rel(decoded.to(BF), x),
    )


def operands(fc):
    proof = json.loads(BINDING.read_text())
    require(fc.bias is None and tensor_sha(fc.weight) == proof["expanded_bf16"], "official FC")
    other = original()
    pilot = baseline()
    require(
        fusion_identity(other) == "257020c00aecd5d71323144b0ce7aa3eb7ad8d65b9304cd1adefab7ebed32849"
        and fusion_identity(pilot)
        == "6374cb13b0bcd6db81b5f4060df0e2d392d22f4d7de5136f864b03246829fff4",
        "wrong alternative FC",
    )
    weights = dict(bf16=fc.weight, original=other.cuda(), q4_k=pilot.to(BF).cuda())
    hashes = {name: tensor_sha(w) for name, w in weights.items()}
    require(len(set(hashes.values())) == 3, "duplicate FC")
    return weights, hashes


def project(ex, weights, norm):
    raw = ex.raw.cuda()
    calls = Counter()

    def fc(source, key):
        calls[key] += 1
        return nn.functional.linear(source, weights[key])

    base = fc(raw, "bf16").cpu()
    if ex.sealed is not None:
        require(torch.equal(base.view(torch.int16), ex.sealed.view(torch.int16)), "writer FC bits")
    compressed, first = roundtrip(base)
    raw_int8, second = roundtrip(ex.raw)
    variants = dict(
        bf16=base,
        int8=compressed,
        raw_int8=fc(raw_int8.to(BF).cuda(), "bf16").cpu(),
        original=fc(raw, "original").cpu(),
        q4_k=fc(raw, "q4_k").cpu(),
    )
    require(tuple(variants) == ARMS and calls == Counter(bf16=2, original=1, q4_k=1), "FC calls")
    inputs = torch.stack([v.to(BF) for v in variants.values()]).cuda()
    normalized = norm(inputs)
    independent = (
        inputs.float() * torch.rsqrt(inputs.float().square().mean(-1, keepdim=True) + 1e-5)
    ).to(BF) * norm.weight
    require(
        torch.equal(normalized, independent) and torch.isfinite(normalized).all(), "hidden norm"
    )
    visible = ex.anchors[-1]
    drift = {}
    for i, (name, v) in enumerate(variants.items()):
        x = inputs[i]
        drift[name] = dict(
            before_cast=rel(v, base),
            before_norm=rel(x, inputs[0]),
            after_norm=rel(normalized[i], normalized[0]),
            visible_before_norm=rel(x[:visible], inputs[0, :visible]),
            visible_after_norm=rel(normalized[i, :visible], normalized[0, :visible]),
            changed_inputs=int((x != inputs[0]).sum()),
            input_sha256=tensor_sha(x),
        )
    require(len({r["input_sha256"] for r in drift.values()}) == len(ARMS), "duplicate inputs")
    return inputs, dict(
        codec=dict(int8=first, raw_int8=second),
        drift=drift,
        fc_calls=calls,
        sealed_exact=ex.sealed is not None,
        visible_positions=visible,
    )


def replay(ex: Example, model, embedding, mask, head, weights):
    inputs, report = project(ex, weights, model.hidden_norm)
    ids = ex.tokens.cuda()
    counts = Counter()
    traces = {name: [] for name in ARMS}
    logits = []
    fc = model.fc
    hooks = []
    try:
        for a in ex.anchors:
            positions = torch.arange(a + 16, device="cuda")[None]
            noise = torch.cat((embedding[a : a + 1], mask.expand(15, -1)))[None]
            if a == ex.anchors.start:
                raw_hidden = check_raw(model, ex.raw.cuda(), noise, positions, a)
                hooks.append(head.register_forward_hook(lambda m, x, y: logits.append(y)))
                modules = [
                    ("norm", model.hidden_norm),
                    ("fc_bypass", model.fc),
                    ("head", head),
                    ("selector", model.candidate_selector.hidden_projection),
                    *[
                        ("conv", c.kernel_projection)
                        for layer in model.layers
                        for c in (layer.attention_conv, layer.mlp_conv)
                    ],
                ]
                for key, module in modules:
                    hooks.append(
                        module.register_forward_hook(lambda m, x, y, k=key: counts.update([k]))
                    )
            gold = ex.tokens[a + 1 : a + 16].tolist()
            for i, name in enumerate(ARMS):
                hidden = model(
                    position_ids=positions,
                    noise_embedding=noise,
                    target_hidden=inputs[i : i + 1, :a],
                )[:, 1:]
                anchor = ids[a : a + 1]
                pred, top, probs = model.propose(hidden, anchor, head, 0.0)
                raw = logits.pop()
                require(
                    not logits
                    and probs is None
                    and pred.shape == (1, 15)
                    and top.shape == (1, 15, 16),
                    "greedy path",
                )
                selector_check(model, hidden, raw, anchor, pred, top)
                if a == ex.anchors.start:
                    require(
                        torch.equal(nn.functional.linear(hidden, head.weight), raw), "full head"
                    )
                    if i == 0:
                        report["raw_prefix_vs_record_hidden_rel_l2"] = rel(hidden, raw_hidden)
                n = len(gold)
                traces[name].append(
                    dict(
                        anchor=a,
                        gold=gold,
                        proposals=pred[0, :n].tolist(),
                        candidates=top[0, :n].tolist(),
                        unary=raw.argmax(-1)[0, :n].tolist(),
                    )
                )
    finally:
        for h in hooks:
            h.remove()
        model.fc = fc
    count = len(ARMS) * len(ex.anchors)
    require(
        counts == Counter(norm=count, fc_bypass=count, head=count, selector=count, conv=10 * count),
        "B1 counters",
    )
    scores = {k: score(trace, traces["bf16"], ex.meta["stored"]) for k, trace in traces.items()}
    return dict(
        meta=ex.meta,
        **report,
        counts=counts,
        traces=traces,
        scores=scores,
        q4_vs_original=paired(traces["q4_k"], traces["original"]),
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--reviewed", type=Path)
    parser.add_argument("--complete-sha256")
    parser.add_argument("--index", type=int)
    parser.add_argument("--anchors", type=int, default=32)
    args = parser.parse_args()
    start = time.monotonic()
    out = HERE / (args.output + ".json")
    require(
        __debug__ and re.fullmatch("[a-zA-Z0-9_-]+", args.output) and not out.exists(), "output"
    )
    rows = examples(args.reviewed, args.complete_sha256, args.index, args.anchors)
    known = json.loads(ACCEPT.read_text())
    for ex in rows:
        for a in ex.anchors:
            hf_check(
                ex.raw,
                ex.tokens,
                a,
                torch.tensor([[int(ex.tokens[a])] + [201818] * 15]),
                torch.arange(a + 16)[None],
            )
    log("HF checks", sum(len(e.anchors) for e in rows))
    mem = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
    require(
        mem >= 14 * 1024**2 and torch.cuda.mem_get_info()[0] > 11 * 1024**3, "host or CUDA memory"
    )
    pins = packages()
    model, emb, head = load(torch.cat([e.tokens for e in rows]))
    import upstream

    require(
        upstream._draft_value(model.config, "output_multiplier", 1.0) == 1.0
        and upstream._draft_value(model.config, "final_logit_softcapping") is None
        and not model.training
        and pins == known["weights"],
        "raw head or weights",
    )
    weights, hashes = operands(model.fc)
    log("three CUDA BF16 operands", hashes)
    result = dict(
        schema="projection-screen-v1",
        synthetic_control=args.reviewed is None,
        batch=1,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
        reduced=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        packages=pins,
        original=ORIGINAL_PIN,
        q4_k=Q4_PIN,
        bf16_operands=hashes,
        code={
            name: digest(HERE / name)
            for name in ("run", "screen.py", "inputs_screen.py", "scoring.py", "references.sha256")
        },
        greedy_prefix=[],
        sampled_label_agreement=[],
    )
    offset = 0
    for ex in rows:
        end = offset + len(ex.tokens)
        report = replay(ex, model, emb[offset:end], emb[-1:], head, weights)
        if ex.sealed is not None and ex.meta["index"] == 0:
            reference_check(report, known)
            result.update(reference_exact_raw=digest(ACCEPT), fused_seal=FUSED)
        offset = end
        result[ex.meta["mode"]].append(report)
        log(
            "row",
            ex.meta["index"],
            ex.meta["mode"],
            report["counts"],
            {k: s["prefix_matches"] for k, s in report["scores"].items()},
        )
    require(offset + 1 == len(emb), "embedding schedule")
    torch.cuda.synchronize()
    result.update(
        seconds=time.monotonic() - start, peak_mib=torch.cuda.max_memory_allocated() // 2**20
    )
    with out.open("x") as f:
        json.dump(result, f, allow_nan=False, sort_keys=True, separators=(",", ":"))
        f.write("\n")
    log("verified projection screen", out.name, digest(out), result["peak_mib"], "MiB")


if __name__ == "__main__":
    main()
