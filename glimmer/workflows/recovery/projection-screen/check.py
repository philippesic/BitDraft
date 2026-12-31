from __future__ import annotations

import argparse
import json
from pathlib import Path

from inputs_screen import ACCEPT, BINDING, HERE, examples
from scoring import ARMS, reference_check

from assets import digest


def check_trace(ex, trace, base, s):
    ids = ex.tokens.tolist()
    lengths = []
    coverage = hits = changes = sets = unary = 0
    diffs = []
    slots = []
    for a, r, ref in zip(ex.anchors, trace, base, strict=True):
        gold = ids[a + 1 : a + 16]
        assert r["gold"] == ref["gold"] == gold and r["anchor"] == ref["anchor"] == a
        n = len(gold)
        slots.append(n)
        k = old = n
        for j in range(n - 1, -1, -1):
            g = gold[j]
            if r["proposals"][j] != g:
                k = j
            if ref["proposals"][j] != g:
                old = j
        lengths.append(k)
        if k != old:
            j = min(k, old)
            lost = r if k < old else ref
            diffs.append(
                dict(
                    anchor=a,
                    reference=old,
                    variant=k,
                    position=a + j + 1,
                    missed_in_top16=gold[j] in lost["candidates"][j],
                )
            )
        for y, v, c, u, b, d in zip(
            gold,
            r["proposals"],
            r["candidates"],
            r["unary"],
            ref["proposals"],
            ref["candidates"],
            strict=True,
        ):
            assert v in c and len(c) == len(set(c)) == 16 and all(0 <= t < 202048 for t in c)
            coverage += y in c
            hits += y == v
            changes += v != b
            sets += sorted(c) != sorted(d)
            unary += v != u
    assert changes == s["changed_proposals"] and sets == s["changed_top16_sets"]
    assert s["changes"] == diffs
    assert s["distinct_first_differences"] == sorted({x["position"] for x in diffs})
    assert s["shorter_prefixes"] == sum(x["variant"] < x["reference"] for x in diffs)
    assert s["longer_prefixes"] == len(diffs) - s["shorter_prefixes"]
    if "by_anchor" not in s:
        return
    assert (
        coverage == s["target_in_top16"]
        and hits == s["proposal_hits"]
        and unary == s["selector_vs_unary"]
    )
    assert lengths == s["by_anchor"] and s["anchors"] == len(lengths)
    assert sum(slots) == s["slots"] and sum(lengths) == s["prefix_matches"]
    full = slots.count(15)
    assert s["full_anchors"] == full
    for j in range(15):
        assert s["eligible"][j] == min(len(trace), max(0, ex.meta["stored"] - j - 1))
        assert s["surviving"][j] == sum(k > j for k in lengths)
        assert s["full_surviving"][j] == sum(k > j for k in lengths[:full])
    assert s["mean_anchor_plus_prefix"] == 1 + sum(lengths) / len(lengths)
    assert s["full_mean_anchor_plus_prefix"] == (1 + sum(lengths[:full]) / full if full else None)
    a = ex.anchors.start
    for step in s["nonoverlap_steps"]:
        assert step == 1 + lengths[a - ex.anchors.start]
        a += step
    assert a > ex.anchors[-1] and len(ids) - a == s["unscored_tail"] >= 0


def check(result, rows):
    assert __debug__ and result["schema"] == "projection-screen-v1" and result["batch"] == 1
    for file, sha in result["code"].items():
        assert digest(HERE / file) == sha
    proof = json.loads(BINDING.read_text())
    known = json.loads(ACCEPT.read_text())
    assert result["bf16_operands"]["bf16"] == proof["expanded_bf16"]
    assert result["packages"] == known["weights"]
    assert len(set(result["bf16_operands"].values())) == 3
    assert result["synthetic_control"] is (rows[0].sealed is not None)
    if result["synthetic_control"]:
        assert (
            result["reference_exact_raw"] == digest(ACCEPT)
            and result["fused_seal"] == proof["fused"]
        )
        reference_check(result["greedy_prefix"][0], known)
    for mode in ("greedy_prefix", "sampled_label_agreement"):
        for r, ex in zip(result[mode], (e for e in rows if e.meta["mode"] == mode), strict=True):
            assert r["meta"] == ex.meta and r["sealed_exact"] is (ex.sealed is not None)
            assert r["visible_positions"] == ex.anchors[-1]
            assert set(r["traces"]) == set(r["scores"]) == set(r["drift"]) == set(ARMS)
            n = 5 * len(ex.anchors)
            assert r["counts"] == dict(conv=10 * n, fc_bypass=n, norm=n, head=n, selector=n)
            assert r["fc_calls"] == dict(bf16=2, original=1, q4_k=1)
            i = ex.meta["index"]
            if ex.sealed is not None:
                assert r["drift"]["bf16"]["input_sha256"] == proof["rows"][i]["fused"]
                assert r["drift"]["original"]["changed_inputs"] == proof["rows"][i]["original_bf16"]
            print(mode, i, "eligible", r["scores"]["bf16"]["eligible"])
            for name in ARMS:
                s, d = r["scores"][name], r["drift"][name]
                check_trace(ex, r["traces"][name], r["traces"]["bf16"], s)
                assert (d["before_norm"] == d["after_norm"] == d["changed_inputs"] == 0) == (
                    name == "bf16"
                )
                print(
                    name,
                    "rel L2 %",
                    *(round(d[k] * 100, 4) for k in ("before_norm", "after_norm")),
                    "changed",
                    s["changed_proposals"],
                    "matched",
                    s["prefix_matches"],
                    "shorter/longer",
                    s["shorter_prefixes"],
                    s["longer_prefixes"],
                    "positions",
                    s["distinct_first_differences"],
                    "surviving",
                    s["surviving"],
                )
            check_trace(ex, r["traces"]["q4_k"], r["traces"]["original"], r["q4_vs_original"])
    print("PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("--reviewed", type=Path)
    parser.add_argument("--complete-sha256")
    parser.add_argument("--index", type=int)
    parser.add_argument("--anchors", type=int, default=32)
    args = parser.parse_args()
    if not __debug__:
        raise ValueError("assertions required")
    check(
        json.loads(args.result.read_text()),
        examples(args.reviewed, args.complete_sha256, args.index, args.anchors),
    )
