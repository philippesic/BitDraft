import native
import sys, json, time, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import torch as t
import triton
import triton.language as tl
from safetensors import safe_open
from transformers import AutoTokenizer, MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel
from glimmer_writer.template import GlimmerTemplateRenderer
from glimmer_writer.spec import (
    GLIMMER_EOG_IDS,
    GLIMMER_FORBIDDEN_ANSWER_IDS,
    GLIMMER_SPECIAL_TOKENS,
)
from glimmer_writer.writer import prepare_glimmer_item, build_glimmer_stream_row, canonical_identity
from glimmer_writer.codec import encode_fused_int8_g128, decode_fused_int8_g128

root = Path(__file__).resolve().parent
p = root.parents[1] / "glimmer-production" / "Muse-Glimmer-1.5-30B-NVFP4"
a = p.with_name(p.name + "-assistant")
cfg = json.loads((p / "config.json").read_text())["text_config"]
taps = (1, 13, 25, 37, 49)
counts = Counter()
bf = t.bfloat16
start = time.perf_counter()


def log(*args):
    t.cuda.synchronize()
    print(
        round(time.perf_counter() - start, 4),
        round(t.cuda.max_memory_allocated() / 2**20),
        *args,
        flush=True,
    )


class Tokenizer(GlimmerTemplateRenderer):
    def tokenize(self, text):
        return tuple(self.hf.encode(text, add_special_tokens=False))


def prepare():
    tok = Tokenizer()
    tok.hf = AutoTokenizer.from_pretrained(p)
    assert tok.hf.chat_template == tok.template_source
    assert all(
        tok.hf.convert_tokens_to_ids(s) == i
        for s, i in GLIMMER_SPECIAL_TOKENS.items()
        if i != 201818
    )
    assert tok.hf.convert_ids_to_tokens(201818) == "<|reserved_special_token_1818|>"
    dc = json.loads((a / "config.json").read_text())["dflash_config"]
    assert dc["mask_token_id"] == 201818 and tuple(dc["target_layer_ids"]) == taps
    assert (
        set(json.loads((p / "generation_config.json").read_text())["eos_token_id"])
        == GLIMMER_EOG_IDS
    )
    m = [dict(role="user", content="Return just the number 42.")]
    for effort in ["high", "low"]:
        prompt = tok.render(m, [], reasoning_effort=effort)
        ids = tok.tokenize(prompt)
        ref = tok.hf.apply_chat_template(
            m,
            add_generation_prompt=True,
            reasoning_effort=effort,
            cutoff_date=tok.cutoff_date,
            current_date=None,
            return_dict=False,
        )
        assert list(ids) == ref and ids.count(200000) == 1 and ids[0] == 200000
        print(effort, len(ids), canonical_identity({"tokens": ref}))
    row = dict(
        id="synthetic-42",
        source="synthetic",
        group="synthetic-42",
        source_key="synthetic-42",
        role="train",
        ancestry="verified",
        messages=m,
        output_cap=48,
        input_tokens=len(ids),
        token_sha256=canonical_identity({"tokens": list(ids)}),
        template_sha256=tok.template_sha256,
    )
    return tok, prepare_glimmer_item(row, tok, 0)


@triton.jit
def unpack(W, S, G, Y, N: tl.constexpr):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    b = tl.load(W + i // 2, i < N, 0).to(tl.int32)
    q = (b >> ((i % 2) * 4)) & 15
    m = q & 7
    v = tl.where(m < 4, m * 0.5, tl.where(m < 6, m - 2.0, 2.0 * m - 8.0))
    scale = tl.load(S + i // 16, i < N, 0.0).to(tl.float32)
    tl.store(Y + i, tl.where(q < 8, v, -v) * scale * tl.load(G), i < N)


def expand(w, s, g):
    y = t.empty((len(w), w.shape[1] * 2), device="cuda", dtype=bf)
    unpack[(triton.cdiv(y.numel(), 1024),)](w, s, g, y, y.numel())
    return y


def ref_expand(w, s, g):
    lut = t.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device=w.device)
    codes = t.stack((w & 15, w >> 4), -1).long().reshape(*s.shape, 16)
    return (lut[codes] * s.float()[..., None] * g).flatten(1).to(bf)


def quant(x, g):
    x = x.float().unflatten(-1, (-1, 16))
    scale = (x.abs().amax(-1, keepdim=True) / (6 * g)).clamp(2**-9, 448).to(
        t.float8_e4m3fn
    ).float() * g
    v = x.abs() / scale
    q = t.where(
        v <= 0.25,
        0.0,
        t.where(
            v < 0.75,
            0.5,
            t.where(
                v <= 1.25,
                1.0,
                t.where(
                    v < 1.75,
                    1.5,
                    t.where(v <= 2.5, 2.0, t.where(v < 3.5, 3.0, t.where(v <= 5.0, 4.0, 6.0))),
                ),
            ),
        ),
    )
    return (q.copysign_(x) * scale).flatten(-2).to(bf)


class Packed(t.nn.Module):
    def __init__(self, get, key, cpu=False):
        super().__init__()
        self.w, self.s, self.g = [
            get(key + "." + name) for name in ["weight", "weight_scale", "weight_scale_2"]
        ]
        assert self.w.dtype == t.uint8 and self.s.dtype == t.float8_e4m3fn and self.g.item() > 0
        assert self.w.shape == (len(self.s), self.s.shape[1] * 8)
        self.g = self.g.cuda()
        if not cpu:
            self.w, self.s = self.w.cuda(), self.s.cuda()
        self.act = None
        if ".mlp." in key:
            self.act = get(key + ".input_scale").cuda()
            assert self.act.item() > 0
        self.key = key

    def forward(self, x):
        counts[self.key] += 1
        if self.act is not None:
            counts["a4"] += 1
            return native.apply(x, self)
        out = []
        for w, s in zip(self.w.split(20480), self.s.split(20480)):
            out.append(t.nn.functional.linear(x, expand(w.cuda(), s.cuda(), self.g)))
        return t.cat(out, -1) if len(out) > 1 else out[0]


def load():
    files = {f.name: safe_open(f, framework="pt") for f in p.glob("*.safetensors")}
    index = json.loads((p / "model.safetensors.index.json").read_text())["weight_map"]

    def get(k):
        return files[index[k]].get_tensor(k)

    config = MuseGlimmerTextConfig(**cfg)
    config._attn_implementation = "sdpa"
    with t.device("meta"):
        net = MuseGlimmerTextModel(config).to(bf).eval()
    prefix = "model.language_model."
    emb = Packed(get, prefix + "embed_tokens", True)
    norm = net.embed_tokens.embed_norm

    def embed(ids):
        i = ids.cpu().flatten()
        w, s = emb.w[i], emb.s.view(t.uint8)[i].view(t.float8_e4m3fn)
        dense = expand(w.cuda(), s.cuda(), emb.g)
        assert t.equal(dense, ref_expand(w, s, emb.g.cpu()).cuda())
        counts["embedding_rows"] += len(i)
        return norm(dense.view(*ids.shape, -1))

    net.embed_tokens.forward = embed
    for name, module in list(net.named_modules()):
        if isinstance(module, t.nn.Linear):
            net.set_submodule(name, Packed(get, prefix + name))
    for key, param in list(net.named_parameters()):
        if key == "embed_tokens.weight":
            continue
        v = get(prefix + key)
        assert v.shape == param.shape and v.dtype == bf
        setattr(net.get_submodule(key.rsplit(".", 1)[0]), "weight", t.nn.Parameter(v.cuda(), False))
    net.rotary_emb = type(net.rotary_emb)(config).cuda()
    head = Packed(get, "lm_head", True)
    return net, head


if __name__ == "__main__" and len(sys.argv) == 1:
    print(len(prepare()[1].prompt))


def logits(head, h):
    x = head(h) * cfg["output_multiplier"]
    c = cfg["final_logit_softcapping"]
    return (x / c).tanh() * c


def compare(name, x, y):
    x, y = x.double(), y.double()
    assert x.shape == y.shape and t.isfinite(x).all() and t.isfinite(y).all()
    print(
        name,
        list(x.shape),
        "rel_l2",
        float((x - y).norm() / y.norm()),
        "max",
        float((x - y).abs().max()),
        "cos",
        float(t.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0)),
    )


@t.inference_mode()
def main(out):
    out.mkdir(exist_ok=False)
    tok, item = prepare()
    target = canonical_identity(
        [s for s in (p.parent / "SHA256SUMS").read_text().splitlines() if p.name + "/" in s]
    )
    log("loading", target)
    net, head = load()
    log("loaded")
    from verify import audit

    audit(net, head, expand, ref_expand, quant, log)
    from verify import verify_mlp

    verify_mlp(net, ref_expand, log)
    for layer in net.modules():
        if isinstance(layer, Packed) and layer.act is not None:
            layer.sw = native.blocked(layer.s)
            del layer.s
    log("native W4A4 ready")
    chunks = {i: [] for i in taps}
    hooks = [
        net.layers[i + 1].register_forward_pre_hook(
            lambda m, args, i=i: chunks[i].append(args[0].cpu())
        )
        for i in taps
    ]
    ids = list(item.prompt)
    cache = None
    answer = []
    steps = []
    for step in range(item.cap + 1):
        before = time.perf_counter()
        if step == 4:
            log("profile start")
        r = net(input_ids=t.tensor([ids], device="cuda"), cache=cache, use_cache=True)
        cache = r.cache
        if step == item.cap:
            break
        if step == 4:
            log("profile before head")
        l = logits(head, r.last_hidden_state[:, -1:])
        if step == 4:
            log("profile after head")
        assert t.isfinite(l).all()
        token = int(l.argmax())
        steps.append(l.cpu())
        log("step", step, "elapsed", time.perf_counter() - before)
        answer.append(token)
        if token in GLIMMER_EOG_IDS:
            break
        ids = [token]
    for h in hooks:
        h.remove()
    eos = answer[-1] in GLIMMER_EOG_IDS
    print("answer ids", answer, "eos", eos)
    row = build_glimmer_stream_row(
        item,
        dict(tokens=answer, stop_type="eos" if eos else "limit"),
        eog_ids=GLIMMER_EOG_IDS,
        forbidden_ids=GLIMMER_FORBIDDEN_ANSWER_IDS,
        target_sha256=target,
        target_precision="NVFP4",
    )
    (out / "synthetic.jsonl").write_text(json.dumps(row) + "\n")
    from seal import seal

    stream = seal(out, p, tok, item, answer)
    captured = t.cat([t.cat(chunks[i], 1) for i in taps], -1)[0]
    assert len(captured) == len(stream)
    del cache, r
    log("replay")
    r = net(input_ids=t.tensor([stream], device="cuda"), use_cache=False, output_hidden_states=True)
    reference = t.cat([r.hidden_states[i + 1] for i in taps], -1)[0].cpu()
    replay = logits(
        head, r.last_hidden_state[:, len(item.prompt) - 1 : len(item.prompt) - 1 + len(answer)]
    ).cpu()
    compare("logits", t.cat(steps, 1), replay)
    print(
        "replay greedy",
        replay.argmax(-1).tolist(),
        (replay.argmax(-1)[0] == t.tensor(answer)).sum().item(),
        "of",
        len(answer),
    )
    for i, x, y in zip(taps, captured.chunk(5, -1), reference.chunk(5, -1)):
        compare("tap " + str(i), x, y)
    log("replayed")
    from verify import scheduled

    scheduled(net, head, stream, len(item.prompt), answer, captured, steps, taps, logits, log)
    from verify import dense_reference

    dense_reference(
        net,
        head,
        list(item.prompt),
        taps,
        logits,
        compare,
        ref_expand,
        log,
        steps[0],
        captured,
        stream,
        answer,
        steps,
    )
    del r, net, head
    with safe_open(a / "model.safetensors", framework="pt") as f:
        fc = Packed(f.get_tensor, "fc")
        fused = fc(captured.cuda()).cpu()
        compare("projected", fused, fc(reference.cuda()).cpu())
    payload = encode_fused_int8_g128(fused.float().numpy(), np.ones(6656, np.float32))
    (out / "fused.bin").write_bytes(payload)
    restored = decode_fused_int8_g128(
        (out / "fused.bin").read_bytes(), expected_tokens=len(stream), expected_hidden=6656
    )
    compare("codec", restored, fused)
    from verify import norm_check

    with safe_open(a / "model.safetensors", framework="pt") as f:
        norm_check(fused, restored, fc, f, captured, ref_expand, compare)
    t.save(dict(raw=captured, fused=fused, stream=stream), out / "features.pt")
    print(
        "counts",
        len(counts),
        counts["a4"],
        counts["embedding_rows"],
        counts["lm_head"],
        counts["fc"],
    )
    assert counts["a4"] == 156 * counts["model.language_model.layers.0.self_attn.q_proj"]
    log("pilot complete")


if __name__ == "__main__" and len(sys.argv) > 1:
    main(root / sys.argv[1])
