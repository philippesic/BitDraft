import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch as t
from alignment import hf_check, selector_check
from glimmer_writer.codec import decode_fused_int8_g128, encode_fused_int8_g128
from metrics import summary
from torch import nn

from assets import (
    BF,
    HERE,
    TARGET,
    digest,
    fixture,
    load,
    log,
    packages,
    require,
    reviewed,
    validate,
)


def rel(x, y):
    return float((x.float() - y.float()).norm() / y.float().norm())


def arms(model, data, payload):
    fc = model.fc
    projection = fc(data["raw"].cuda()).cpu()
    fused = data.get("fused", projection)
    drift = rel(projection, fused)
    require(t.equal(projection, fused), "projection drift")
    encoded = encode_fused_int8_g128(fused.float().numpy(), np.ones(6656, np.float32))
    if payload is not None:
        require(payload == encoded, "writer payload mismatch")
    decoded = decode_fused_int8_g128(encoded, expected_tokens=len(fused), expected_hidden=6656)
    variants = dict(bf16=fused, fp16=fused.half(), int8=decoded)
    if "fused" in data:
        variants["cpu_raw_fc"] = nn.functional.linear(data["raw"], fc.weight.cpu())
        require(rel(variants["cpu_raw_fc"], projection) < 0.01, "CPU projection drift")
    norm = model.hidden_norm
    inputs = t.stack([v.to(BF) for v in variants.values()]).cuda()
    normalized = norm(inputs)
    independent = (
        inputs.float() * t.rsqrt(inputs.float().square().mean(dim=-1, keepdim=True) + 1e-5)
    ).to(BF) * norm.weight
    require(t.equal(normalized, independent) and t.isfinite(normalized).all(), "norm")
    report = dict(
        baseline="captured CUDA BF16" if "fused" in data else "CUDA BF16 from direct raw taps",
        projection_rel_l2=drift if "fused" in data else None,
        fc_shape=list(fc.weight.shape),
        epsilon=norm.variance_epsilon,
        bf16_bytes=fused.nbytes,
        codec_bytes=len(encoded),
        codec_sha256=hashlib.sha256(encoded).hexdigest(),
        codec_exact_fixture=payload is not None,
        before_norm={k: rel(v, fused) for k, v in variants.items()},
        after_norm={k: rel(x, normalized[0]) for k, x in zip(variants, normalized, strict=True)},
        changed_inputs={
            k: int((x != inputs[0]).sum()) for k, x in zip(variants, inputs, strict=True)
        },
    )
    log("storage", report)
    return list(variants), inputs, report


def check_raw(model, raw, emb, positions, p):
    projected = model.fc(raw[:p][None])
    result = model(position_ids=positions, noise_embedding=emb, target_hidden=raw[:p][None])
    model.fc = nn.Identity()
    bypass = model(position_ids=positions, noise_embedding=emb, target_hidden=projected)
    require(t.equal(result, bypass), "raw and pre-norm forward mismatch")
    return result[:, 1:]


def record(traces, names, ids, a, proposals, candidates, unary, scaled):
    n = min(15, len(ids) - 1 - a)
    gold = ids[a + 1 : a + 1 + n].tolist()
    for i, name in enumerate(names):
        traces[name].append(
            dict(
                anchor=a,
                gold=gold,
                proposals=proposals[i, :n].tolist(),
                candidates=candidates[i, :n].tolist(),
                unary=unary[i, :n].tolist(),
                target_scaled=scaled[i, :n].tolist(),
            )
        )


@t.inference_mode()
def diagnose(source, limit):
    row, data, payload, pins = source
    ids, p = validate(row, data)
    anchors = range(p, min(p + limit, len(ids) - 1))
    require(len(anchors) > 0, "empty")
    for a in anchors:
        hf_check(
            data["raw"], ids, a, t.tensor([[int(ids[a])] + [201818] * 15]), t.arange(a + 16)[None]
        )
    log("HF candidate generator verified", len(anchors), "prefixes")
    mem = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
    require(mem >= 14 * 1024**2, "need 14 GiB available host RAM")
    require(t.cuda.mem_get_info()[0] > 11 * 1024**3, "insufficient free VRAM")
    weights = packages()
    model, emb, head = load(ids)
    names, features, storage = arms(model, data, payload)
    ids = ids.cuda()
    cfg = json.loads((TARGET / "config.json").read_text())["text_config"]
    cap = cfg["final_logit_softcapping"]
    multiplier = cfg["output_multiplier"]
    paths = Counter()
    traces = {k: [] for k in names}
    batch = len(names)
    captured = []
    head.register_forward_hook(lambda m, args, out: captured.append(out))
    for a in anchors:
        positions = t.arange(a + 16, device="cuda")[None]
        noise = t.cat((emb[a : a + 1], emb[-1:].expand(15, -1)))[None]
        if a == p:
            raw_hidden = check_raw(model, data["raw"].cuda(), noise, positions, p)
            for key, module in [
                ("norm", model.hidden_norm),
                ("selector", model.candidate_selector.hidden_projection),
                ("fc_bypass", model.fc),
                ("head", head),
                *[
                    ("conv", conv.kernel_projection)
                    for layer in model.layers
                    for conv in (layer.attention_conv, layer.mlp_conv)
                ],
            ]:
                module.register_forward_hook(lambda m, x, y, key=key: paths.update([key]))
        for i, name in enumerate(names):
            hidden = model(
                position_ids=positions,
                noise_embedding=noise,
                target_hidden=features[i : i + 1, :a],
            )[:, 1:]
            anchor_ids = ids[a : a + 1]
            proposals, candidates, _ = model.propose(hidden, anchor_ids, head, 0.0)
            logits = captured.pop()
            require(
                not captured and proposals.shape == (1, 15) and candidates.shape == (1, 15, 16),
                "proposal path",
            )
            selector_check(model, hidden, logits, anchor_ids, proposals, candidates)
            if a == p:
                require(
                    t.equal(nn.functional.linear(hidden, head.weight), logits),
                    "sliced head mismatch",
                )
                if i == 0:
                    raw_rel = rel(hidden[0], raw_hidden[0])
                    log("raw/bypass exact, prefix vs full capture FC hidden rel L2", raw_rel)
            adjusted = ((logits * multiplier) / cap).tanh() * cap
            scaled, _, _ = model.candidate_selector.select(hidden, adjusted, anchor_ids, 0.0)
            record(traces, [name], ids, a, proposals, candidates, logits.argmax(-1), scaled)
        log(
            "anchor",
            a,
            "scored",
            len(traces["bf16"][-1]["gold"]),
            "first",
            [traces[k][-1]["proposals"][0] for k in names],
        )
    n = len(anchors) * batch
    require(
        paths == Counter(norm=n, selector=2 * n, fc_bypass=n, head=n, conv=10 * n), "path counters"
    )
    summaries = {k: summary(v, traces["bf16"], len(ids) - p) for k, v in traces.items()}
    for name, x in summaries.items():
        log(name, x)
    return dict(
        schema="dflash2-matched-v1",
        pins=pins,
        weights=weights,
        code={
            k: digest(HERE / k)
            for k in [
                "assets.py",
                "diagnose.py",
                "metrics.py",
                "alignment.py",
                "upstream.py",
                "run",
                "../writer/glimmer_writer/codec.py",
                "../official-run/deps/transformers/generation/candidate_generator.py",
                "../official-run/deps/transformers/models/qwen3/modeling_qwen3.py",
            ]
        },
        torch=t.__version__,
        gpu=t.cuda.get_device_name(),
        peak_mib=t.cuda.max_memory_allocated() // 2**20,
        full_head_checked=True,
        threads=t.get_num_threads(),
        tokens_sha256=row["stream"]["tokens_sha256"],
        prompt=p,
        stored=len(ids) - p,
        anchor_limit=limit,
        storage=storage,
        hf_alignment_checks=len(anchors),
        batch_size=1,
        raw_bypass_exact=True,
        first_raw_hidden_prefix_fc_rel_l2=raw_rel,
        counts=paths,
        summaries=summaries,
        traces=traces,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--reviewed", type=Path)
    parser.add_argument("--complete-sha256")
    parser.add_argument("--index", type=int)
    parser.add_argument("--anchors", type=int, default=32)
    args = parser.parse_args()
    require(
        __debug__ and t.cuda.is_available() and t.get_num_threads() <= 2,
        "use run",
    )
    require(
        1 <= args.anchors <= 32 and re.fullmatch(r"[a-zA-Z0-9_-]+", args.out),
        "invalid bounds or output name",
    )
    out = HERE / (args.out + ".json")
    require(not out.exists(), "choose fresh output name")
    log("start", args.out)
    if args.reviewed:
        require(
            args.index is not None and args.complete_sha256, "review digest and row index required"
        )
        source = reviewed(args.reviewed, args.complete_sha256, args.index)
    else:
        require(args.index is None and args.complete_sha256 is None, "missing reviewed directory")
        source = fixture()
    result = diagnose(source, args.anchors)
    with out.open("x") as f:
        json.dump(result, f, sort_keys=True, allow_nan=False)
        f.write("\n")
    log("saved", out.name, digest(out))


if __name__ == "__main__":
    main()
