import gc
import hashlib
import json
import resource
import sys
import time
from functools import partial
from statistics import median

import accelerate_nv as fast
import pilot as p
import torch as t

import native

now = time.perf_counter
MiB = 2**20


def stats():
    free, total = t.cuda.mem_get_info()
    return dict(
        allocated=t.cuda.memory_allocated() // MiB,
        peak=t.cuda.max_memory_allocated() // MiB,
        reserved=t.cuda.max_memory_reserved() // MiB,
        free=free // MiB,
        total=total // MiB,
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
    )


def emit(label, **kw):
    print(label, json.dumps(kw, sort_keys=True), flush=True)


def digest(chunks):
    h = hashlib.sha256()
    size = 0
    for c in chunks:
        assert c.dtype == t.bfloat16 and t.isfinite(c).all()
        h.update(c.contiguous().view(t.uint8).numpy())
        size += c.numel()
    return size, h.hexdigest()


def generate(net, head, prompt, n, name, *, clear_cache=True):
    if clear_cache:
        gc.collect()
        t.cuda.empty_cache()
    t.cuda.reset_peak_memory_stats()
    p.counts.clear()
    taps = {i: [] for i in p.taps}
    hooks = [
        net.layers[i + 1].register_forward_pre_hook(
            lambda m, args, i=i: taps[i].append(args[0].cpu())
        )
        for i in p.taps
    ]
    tokens, logits, timings = [], [], []
    ids = prompt
    cache = None
    t.cuda.synchronize()
    start = now()
    try:
        for step in range(n + 1):
            before = now()
            out = net(input_ids=t.tensor([ids], device="cuda"), cache=cache, use_cache=True)
            cache = out.cache
            t.cuda.synchronize()
            mid = now()
            if step == n:
                break
            y = p.logits(head, out.last_hidden_state[:, -1:])
            assert t.isfinite(y).all()
            token = int(y.argmax())
            logits.append(y.cpu())
            tokens.append(token)
            timings.append(((mid - before) * 1000, (now() - mid) * 1000))
            if token in p.GLIMMER_EOG_IDS:
                break
            ids = [token]
        elapsed = now() - start
    finally:
        for h in hooks:
            h.remove()
    assert p.counts["lm_head"] == len(tokens)
    eos = tokens[-1] in p.GLIMMER_EOG_IDS
    steps = len(tokens) + int(not eos)
    replays = p.counts["replays"]
    assert replays == (52 * (steps - 1) if name == "graph" else 0)
    eager = 156 * steps - replays * 3
    assert p.counts["a4"] == eager
    assert p.counts["embedding_rows"] == len(prompt) + steps - 1
    assert p.counts["fast_pack"] == (
        eager if name in ("fast", "tile", "graph", "defer", "pack") else 0
    )
    assert head.w.is_cuda == head.s.is_cuda == (name not in ("cpu", "pack"))
    assert p.counts["tiled_head"] == (len(tokens) if name in ("tile", "graph", "defer") else 0)
    assert (
        p.counts["deferred"] == p.counts["restored"] == int(name == "defer" and len(prompt) > 2048)
    )
    memory = stats()
    raw = digest(c for group in taps.values() for c in group)
    assert raw[0] == 33280 * p.counts["embedding_rows"]
    result = dict(raw=raw, logits=digest(logits), tokens=tokens)
    emit(
        "measure",
        name=name,
        prompt=len(prompt),
        n=len(tokens),
        sec=round(elapsed, 5),
        prefill_ms=round(sum(timings[0]), 3),
        net_ms=round(median(x for x, _ in timings[1:]), 3),
        head_ms=round(median(y for _, y in timings[1:]), 3),
        decode_ms=round(sum(x + y for x, y in timings[1:]) / (len(tokens) - 1), 3),
        deferred=p.counts["deferred"],
        restored=p.counts["restored"],
        graphs=replays,
        eos=eos,
        fast_pack=p.counts["fast_pack"],
        tiled=p.counts["tiled_head"],
        device=str(head.w.device),
        **memory,
        **result,
    )
    return result


def pack_check(net):
    count = 0
    for layer in net.modules():
        if not isinstance(layer, p.Packed) or layer.act is None:
            continue
        k = layer.w.shape[1] * 2
        for m in (1, 148) if count < 3 else (1,):
            x = t.randn((m, k), device="cuda", dtype=t.bfloat16)
            x[0, :16] = (
                t.tensor(
                    [
                        0,
                        0.25,
                        0.75,
                        1.25,
                        1.75,
                        2.5,
                        3.5,
                        5.0,
                        6.0,
                        -0.25,
                        -0.75,
                        -1.25,
                        -1.75,
                        -2.5,
                        -3.5,
                        -5.0,
                    ],
                    device="cuda",
                )
                * layer.act
            )
            x[0, 16:32] = 0
            q, s = native.pack(x, layer.act)
            a, b = fast.pack(x, layer.act)
            assert t.equal(a, q) and t.equal(b.view(t.uint8), native.blocked(s).view(t.uint8)), (
                layer.key
            )
        count += 1
    assert count == 156
    emit("pack_verified", count=count)


@t.inference_mode()
def main():
    t.manual_seed(42)
    tok, item = p.prepare()
    orig = list(item.prompt)
    start = now()
    p.safe_open = partial(p.safe_open, backend="pread")
    net, head = p.load()
    for layer in net.modules():
        if isinstance(layer, p.Packed) and layer.act is not None:
            layer.sw = native.blocked(layer.s)
            del layer.s
    t.cuda.synchronize()
    emit("loaded", sec=now() - start, **stats())
    pack_check(net)
    cpu_head = head.w, head.s
    cpu_mlp = [
        (layer, layer.forward)
        for layer in net.modules()
        if isinstance(layer, p.Packed) and layer.act is not None
    ]
    cpu_forward = head.forward
    base = [layer.mlp.forward for layer in net.layers]
    graphs = None
    handles = []

    def arm(name):
        while handles:
            handles.pop().remove()
        nonlocal graphs
        for layer, forward in zip(net.layers, base, strict=True):
            layer.mlp.forward = forward
        head.forward = cpu_forward
        head.w, head.s = cpu_head
        for layer, forward in cpu_mlp:
            layer.forward = forward
        if name != "cpu":
            fast.enable(net, head, p, fast_pack=name != "gpu", gpu=name != "pack")
        if name in ("tile", "graph", "defer"):
            fast.tile(head, p)
        if name == "defer":
            handles.extend(fast.defer(net, head, p, cpu_head))
        if name == "graph":
            import graph_probe

            if graphs is None:
                start = now()
                graphs = graph_probe.capture(net, p)
                t.cuda.synchronize()
                emit("graph_init", sec=now() - start, **stats())
            for layer, forward in zip(net.layers, graphs, strict=True):
                layer.mlp.forward = forward

    for name in ["cpu", "fast", "tile"]:
        arm(name)
        generate(net, head, orig, 3, name)
    for arg in sys.argv[1:]:
        length, n, order = arg.split("/")
        if length == "high":
            text = tok.render(
                [
                    dict(
                        role="user",
                        content="List the first twenty squares in increasing order and give their sum.",
                    )
                ],
                [],
                reasoning_effort="high",
            )
            orig = list(tok.tokenize(text))
            length = len(orig)
        else:
            orig = list(item.prompt)
        length, n = int(length), int(n)
        filler = ([328, 19669, 9586, 1910, 290, 1416, 220, 3763] * (length // 8 + 1))[
            : length - len(orig)
        ]
        prompt = orig[:-20] + filler + orig[-20:]
        assert len(prompt) == length
        ref = None
        for name in order.split(","):
            arm(name)
            try:
                result = generate(net, head, prompt, n, name)
            except t.cuda.OutOfMemoryError as error:
                emit("oom", prompt=length, name=name, reason=str(error), **stats())
                continue
            if ref is None:
                ref = result
            else:
                assert ref == result, (name, length)
                emit("matched", name=name, prompt=length)
    print("speed complete")


if __name__ == "__main__":
    main()
