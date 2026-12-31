from __future__ import annotations

import re
import resource
import sys
import time
from dataclasses import replace
from pathlib import Path

import reviewed_input as reader
import screen
import torch
import upstream
from alignment import selector_check
from geometry import tails
from prepare import SUITES
from scoring import ARMS, paired, reference_check
from sealed_input import require
from source_rows import HERE, MODES, SHORT_REF, reopen
from witness import observe

from assets import digest, load, log, packages
from bitdraft.io import canonical_json, read_json

PLAN_PIN = "837e1c971775f672ffa850da85d2f75f61a80d9f80f38c36c0edda3fe20e009b"


def code():
    return {
        name: digest(HERE / name)
        for name in (
            "run",
            "queue",
            "source_rows.py",
            "prepare.py",
            "geometry.py",
            "replay.py",
            "witness.py",
            "dependencies.sha256",
        )
    }


def run_screen(ex, model, emb, mask, head, weights, inclusive=False):
    schedule = [ex.anchors.start] * 2 + [a for a in ex.anchors for _ in ARMS]
    with observe(model, schedule, emb, mask, inclusive) as record:
        report = screen.replay(ex, model, emb, mask, head, weights)
    require(record["hidden"][0] == record["hidden"][1], "raw bypass")
    report["witness"] = record
    return report


def poison(ex, base, model, emb, mask, head, weights):
    a = ex.anchors.start
    tokens = ex.tokens.clone()
    tokens[a + 1 :] = (tokens[a + 1 :] + 1) % 202048
    raw = ex.raw.clone()
    raw[a:] *= -1
    altered = emb.clone()
    altered[a + 1 :] *= -1
    require(
        not torch.equal(raw[a:], ex.raw[a:]) and not torch.equal(altered[a + 1 :], emb[a + 1 :]),
        "poison",
    )
    changed = replace(ex, raw=raw, tokens=tokens, anchors=range(a, a + 1))
    probe = run_screen(changed, model, altered, mask, head, weights)
    require(
        probe["witness"]["hidden"] == base["witness"]["hidden"][: 2 + len(ARMS)],
        "future hidden leak",
    )
    for name in ARMS:
        x, y = base["traces"][name][0], probe["traces"][name][0]
        require(
            x["gold"] != y["gold"]
            and (x | dict(gold=y["gold"])) == y
            and base["drift"][name]["input_sha256"] != probe["drift"][name]["input_sha256"],
            "future label or tap leak",
        )
    return probe["witness"]


def tail_check(ex, model, emb, mask, head):
    out = []
    for a in tails(ex):
        ids = ex.tokens[a : a + 1].cuda()
        positions = torch.arange(a + 16, device="cuda")[None]
        noise = torch.cat((emb[a : a + 1], mask.expand(15, -1)))[None]
        raw = ex.raw[:a].cuda()[None]
        with observe(model, [a] * 3, emb, mask) as observed:

            def forward(positions=positions, noise=noise, raw=raw):
                return model(position_ids=positions, noise_embedding=noise, target_hidden=raw)[
                    :, 1:
                ]

            clean = forward()
            raw[:, : a - 2047].neg_()
            require(torch.equal(clean, forward()), "masked prefix leak")
            raw[:, -1].neg_()
            require(not torch.equal(clean, forward()), "insensitive to visible feature")
        pred, top, _ = model.propose(clean, ids, head, 0.0)
        logits = head(clean)
        selector_check(model, clean, logits, ids, pred, top)
        gold = ex.tokens[a + 1 : a + 16].tolist()
        out.append(
            dict(
                anchor=a,
                first_visible=a - 2047,
                last_position=a + 15,
                gold=gold,
                proposals=pred[0, : len(gold)].tolist(),
                candidates=top[0, : len(gold)].tolist(),
                unary=logits.argmax(-1)[0, : len(gold)].tolist(),
                witness=observed,
            )
        )
    return out


def compare_short(report, ref):
    prior = next(
        row
        for row in ref[report["meta"]["mode"]]
        if row["meta"]["index"] == report["meta"]["index"]
    )
    for key in (
        "traces",
        "scores",
        "q4_vs_original",
        "counts",
        "fc_calls",
        "codec",
        "drift",
        "raw_prefix_vs_record_hidden_rel_l2",
    ):
        require(report[key] == prior[key], "short reference " + key)
    if report["meta"]["index"] == 0:
        reference_check(report, read_json(screen.ACCEPT))


def diagnose(ex, model, emb, mask, head, weights, ref=None):
    base = run_screen(ex, model, emb, mask, head, weights)
    if ref is not None:
        compare_short(base, ref)
    log(
        "reference",
        ex.meta["index"],
        ex.meta["mode"],
        [base["scores"][k]["prefix_matches"] for k in ARMS],
    )
    base["future_probe"] = poison(ex, base, model, emb, mask, head, weights)
    base["tails"] = tail_check(ex, model, emb, mask, head)
    if ex.anchors[-1] + 15 >= 2048:
        other = run_screen(ex, model, emb, mask, head, weights, True)
        require(
            other["drift"] == base["drift"] and other["codec"] == base["codec"],
            "mask control changed inputs",
        )
        base["hf_inclusive"] = other
        base["boundary_delta"] = {k: paired(other["traces"][k], base["traces"][k]) for k in ARMS}
    return base


@torch.inference_mode()
def main(name):
    require(
        __debug__ and re.fullmatch("[a-zA-Z0-9_-]+", name) and torch.get_num_threads() <= 2,
        "wrapper",
    )
    out = HERE / (name + ".json")
    require(
        not out.exists() and digest(HERE / "plan.json") == PLAN_PIN, "fresh output and pinned plan"
    )
    start = time.monotonic()
    plan = read_json(HERE / "plan.json")
    ref = read_json(SHORT_REF)
    require(
        torch.cuda.get_device_name() == "NVIDIA GeForce RTX 5080"
        and torch.cuda.mem_get_info()[0] >= 13 * 2**30
        and int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
        >= 14 * 2**20,
        "resources",
    )
    require(set(plan) == set(SUITES), "fixture inventory")
    pins = packages()
    require(pins == ref["packages"], "packages")
    rows = [
        (suite, entry, reopen(reader.WRITER / "synthetic" / suite, entry, True))
        for suite in SUITES
        for entry in plan[suite]
    ]
    model, embedding, head = load(torch.cat([ex.tokens for _, _, ex in rows]))
    require(
        not model.training
        and len(model.layers) == 5
        and all(
            layer.self_attn.sliding_window == 2048 and not layer.self_attn.is_causal
            for layer in model.layers
        )
        and upstream._draft_value(model.config, "output_multiplier", 1.0) == 1.0
        and upstream._draft_value(model.config, "final_logit_softcapping") is None
        and model.config.max_position_embeddings >= 4110,
        "assistant configuration",
    )
    weights, hashes = screen.operands(model.fc)
    require(hashes == ref["bf16_operands"], "projection weights")
    result = dict(
        schema="reviewed-projection-v1",
        synthetic=True,
        training_approved=False,
        isolation_certified=False,
        purpose="offline diagnostics only",
        batch=1,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
        reduced=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        plan=PLAN_PIN,
        packages=pins,
        original=screen.ORIGINAL_PIN,
        q4_k=screen.Q4_PIN,
        bf16_operands=hashes,
        reference=digest(SHORT_REF),
        code=code(),
        mask="abs(q-k)<2048",
        sensitivity="abs(q-k)<=2048",
        suites={s: {mode: [] for mode in MODES} for s in SUITES},
    )
    offset = 0
    for index, (suite, entry, ex) in enumerate(rows):
        end = offset + len(ex.tokens)
        log("begin", suite, ex.meta["index"], len(ex.tokens), ex.anchors)
        report = diagnose(
            ex,
            model,
            embedding[offset:end],
            embedding[-1:],
            head,
            weights,
            ref if suite == "short02" else None,
        )
        report["alignment"] = entry["alignment"]
        result["suites"][suite][ex.meta["mode"]].append(report)
        offset = end
        log(
            "verified_rows=" + str(index + 1),
            report["counts"],
            "tail",
            len(report["tails"]),
            "boundary",
            "hf_inclusive" in report,
        )
    require(offset + 1 == len(embedding), "embedding schedule")
    torch.cuda.synchronize()
    result.update(
        seconds=time.monotonic() - start,
        peak_cuda_mib=torch.cuda.max_memory_allocated() // 2**20,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
    )
    with out.open("xb") as file:
        file.write(canonical_json(result))
    log(
        "completed reviewed projection",
        out.name,
        digest(out),
        result["peak_cuda_mib"],
        result["peak_rss_mib"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
