import re
import resource
import sys
import time
from pathlib import Path

import screen
import torch
import upstream
from alignment import selector_check
from fixtures_width import PIN, PLAN, D, rows
from observed import watch
from provenance import tensor_sha
from scoring import ARMS
from sealed_input import require
from torch.nn import functional as F

from assets import digest, load, log, packages
from bitdraft.io import canonical_json


def replay(ex, prior, model, emb, mask, head, weights):
    inputs, report = screen.project(ex, weights, model.hidden_norm)
    for k in ("drift", "codec", "fc_calls"):
        require(report[k] == prior[k], k)
    ids = ex.tokens.cuda()
    traces = []
    with watch(model, head, inputs, emb, mask) as (begin, scored, state, counts):
        for j, a in enumerate(ex.anchors):
            gold = ex.tokens[a + 1 : a + 16].tolist()
            record = dict(anchor=a, gold=gold, arms={})
            for i, arm in enumerate(ARMS):

                def forward(w, keep, i=i, a=a):
                    pos, attn = begin(i, a, w, keep)
                    x = torch.cat((emb[a : a + 1], mask.expand(w - 1, -1)))[None]
                    return model(
                        position_ids=pos,
                        noise_embedding=x,
                        target_hidden=inputs[i : i + 1, :a],
                        attention_mask=attn,
                    )

                def predict(y, d, key, a=a, j=j, gold=gold):
                    h = y[:, 1 : d + 1]
                    anchor = ids[a : a + 1]
                    scored(key, d)
                    pred, top, probs = model.propose(h, anchor, head, 0.0)
                    (raw,) = state["logits"]
                    require(
                        probs is None and pred.shape == (1, d) and top.shape == (1, d, 16), "greedy"
                    )
                    selector_check(model, h, raw, anchor, pred, top)
                    if j == 0:
                        require(torch.equal(F.linear(h, head.weight), raw), "raw logits")
                    n = min(d, len(gold))
                    return dict(
                        proposals=pred[0, :n].tolist(),
                        unary=raw.argmax(-1)[0, :n].tolist(),
                        candidates=top[0, :n].tolist(),
                        hidden=tensor_sha(h),
                        logits=tensor_sha(raw),
                    )

                full = forward(16, 16)
                ref = predict(full, 15, "full")
                require(
                    tensor_sha(full) == prior["witness"]["hidden"][2 + j * len(ARMS) + i],
                    "hidden reference",
                )
                require(
                    dict(
                        anchor=a,
                        gold=gold,
                        **{k: ref[k] for k in ("proposals", "unary", "candidates")},
                    )
                    == prior["traces"][arm][j],
                    "trace reference",
                )
                detail = dict(full=ref, full_hash=tensor_sha(full))
                ref["sliced_logits"] = {
                    str(w): tensor_sha(state["logits"][0][:, : w - 1]) for w in (4, 6)
                }
                for w in (4, 6):
                    d = w - 1
                    sliced = predict(full, d, f"slice{w}")
                    actual = forward(w, w)
                    narrow = predict(actual, d, f"actual{w}")
                    padded = forward(16, w)
                    blocked = predict(padded, d, f"blocked{w}")
                    for label, x, p in [("actual", actual, narrow), ("blocked", padded, blocked)]:
                        p["full_hash"] = tensor_sha(x)
                        p["rel_l2"] = float(
                            torch.linalg.vector_norm(x[:, 1:w].float() - full[:, 1:w].float())
                            / torch.linalg.vector_norm(full[:, 1:w].float())
                        )
                        detail[label + str(w)] = p
                    detail["slice" + str(w)] = sliced
                record["arms"][arm] = detail
            traces.append(record)
            if (j + 1) % 10 == 0:
                log("anchor", a, "verified", j + 1)
    n = len(ex.anchors) * len(ARMS)
    for name, c in counts.items():
        if "/" in name:
            w, k = map(int, name.split("/"))
            require(
                c["forward"] == n
                and c["override"] == n * (k < w)
                and c["query_slots"] == w * n
                and c["key_slots"] == sum(a + w for a in ex.anchors) * len(ARMS),
                "forward count",
            )
        else:
            require(c["head"] == c["selector"] == n, "score count")
    require(len(counts) == 12, "all paths")
    return dict(
        traces=traces,
        counts=counts,
        inputs={k: v["input_sha256"] for k, v in report["drift"].items()},
    )


@torch.inference_mode()
def main(name):
    start = time.monotonic()
    out = D / (name + ".json")
    require(
        re.fullmatch("[a-z0-9_-]+", name)
        and not out.exists()
        and torch.get_num_threads() <= 2
        and __debug__,
        "wrapper",
    )
    require(
        torch.cuda.get_device_name() == "NVIDIA GeForce RTX 5080"
        and torch.cuda.mem_get_info()[0] >= 13 * 2**30,
        "GPU",
    )
    require(
        int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) >= 14 * 2**20,
        "host",
    )
    ref, fixtures = rows()
    require(
        packages() == ref["packages"]
        and str(torch.__version__) == ref["torch"]
        and torch.version.cuda == ref["cuda"]
        and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction == ref["reduced"],
        "pins",
    )
    model, embedding, head = load(torch.cat([ex.tokens for _, ex, _ in fixtures]))
    require(
        not model.training
        and len(model.layers) == 5
        and all(
            layer.self_attn.sliding_window == 2048 and not layer.self_attn.is_causal
            for layer in model.layers
        )
        and upstream._draft_value(model.config, "output_multiplier", 1.0) == 1.0
        and upstream._draft_value(model.config, "final_logit_softcapping") is None,
        "configuration",
    )
    weights, hashes = screen.operands(model.fc)
    require(hashes == ref["bf16_operands"], "FC")
    model.fc = torch.nn.Identity()
    data = dict(
        ref=PIN,
        plan=PLAN,
        synthetic=True,
        purpose="offline diagnostics only",
        packages=ref["packages"],
        fc=hashes,
        source={
            k: digest(D / k)
            for k in (
                "measure.py",
                "observed.py",
                "fixtures_width.py",
                "run",
                "queue",
                "inputs.sha256",
            )
        },
        rows={},
    )
    offset = 0
    for idx, (key, ex, prior) in enumerate(fixtures):
        end = offset + len(ex.tokens)
        log("begin", key, ex.anchors)
        report = replay(ex, prior, model, embedding[offset:end], embedding[-1:], head, weights)
        if key == "mixed01.4":
            require(report == data["rows"]["short02.0"], "repeat")
        data["rows"][key] = report
        offset = end
        log("verified_rows=" + str(idx + 1), key, report["counts"]["4/4"])
    require(offset + 1 == len(embedding), "embedding schedule")
    torch.cuda.synchronize()
    data.update(
        seconds=time.monotonic() - start,
        peak_cuda_mib=torch.cuda.max_memory_allocated() // 2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved() // 2**20,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
    )
    with out.open("xb") as f:
        f.write(canonical_json(data))
    log("completed width comparison", digest(out), data["peak_cuda_mib"], data["peak_rss_mib"])


if __name__ == "__main__":
    main(*sys.argv[1:])
