import ast
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
gold_row = json.loads((HERE.parent / "official-run/official6/synthetic.jsonl").read_text())[
    "stream"
]
tokens = gold_row["tokens"]
start = gold_row["prompt_tokens"]
r = json.loads(Path(sys.argv[1]).read_text())
assert r["prompt"] == start and r["stored"] == len(tokens) - start == 24
assert r["tokens_sha256"] == gold_row["tokens_sha256"]
assert r["raw_bypass_exact"] and r["hf_alignment_checks"] == 23
b1 = r.get("batch_size") == 1
n = 92 if b1 else 23
assert r["counts"] == {"conv": 10 * n, "fc_bypass": n, "norm": n, "head": n, "selector": 2 * n}
for path, sha in r["code"].items():
    if not b1 and path == "diagnose.py":
        path = "batched.py"
    assert hashlib.sha256((HERE / path).read_bytes()).hexdigest() == sha, path
traces = r["traces"]
assert set(traces) == {"bf16", "fp16", "int8", "cpu_raw_fc"}
assert traces["bf16"] == traces["fp16"]
assert r["storage"]["codec_exact_fixture"] and r["storage"]["changed_inputs"]["int8"] > 0
assert r["storage"]["codec_sha256"] == r["pins"]["fused.bin"]
smoke = [x for x in (HERE / "smoke.log").read_text().splitlines() if "s [[" in x]
first = ast.literal_eval(smoke[0].split("s ", 1)[1].split("]]", 1)[0] + "]]")[0]
assert r["full_head_checked"] and r["storage"]["projection_rel_l2"] == 0
assert r["storage"]["changed_inputs"]["fp16"] == 0
print(
    "First raw window CPU vs CUDA",
    sum(x == y for x, y in zip(first, traces["cpu_raw_fc"][0]["proposals"], strict=True)),
    "of",
    len(first),
    "matches",
)


def lengths(trace, field):
    result = []
    for a, item in enumerate(trace, start):
        gold = tokens[a + 1 : a + 16]
        assert item["anchor"] == a and item["gold"] == gold and len(gold) == len(item[field])
        result.append(next((i for i, y in enumerate(gold) if y != item[field][i]), len(gold)))
    return result


base = lengths(traces["bf16"], "proposals")
for arm, trace in traces.items():
    s = r["summaries"][arm]
    lens = lengths(trace, "proposals")
    unary = lengths(trace, "unary")
    alt = lengths(trace, "target_scaled")
    assert len(lens) == 23 and sum(len(row["gold"]) for row in trace) == s["slots"] == 240
    assert s["eligible"] == list(range(23, 8, -1))
    assert s["surviving"] == [sum(l >= d for l in lens) for d in range(1, 16)]
    assert s["full_surviving"] == [sum(l >= d for l in lens[:9]) for d in range(1, 16)]
    assert s["committed_by_anchor"] == [1 + l for l in lens]
    assert s["mean_committed"] == (23 + sum(lens)) / 23
    assert abs(s["full_mean_committed"] - (9 + sum(lens[:9])) / 9) < 1e-10
    assert s["prefix_accepted"] == sum(lens)
    assert s["target_in_top16"] == sum(
        y in c for row in trace for y, c in zip(row["gold"], row["candidates"], strict=True)
    )
    assert s["proposal_hits"] == sum(
        y == v for row in trace for y, v in zip(row["gold"], row["proposals"], strict=True)
    )
    assert s["changed_proposals"] == sum(
        v != b
        for row, ref in zip(trace, traces["bf16"], strict=True)
        for v, b in zip(row["proposals"], ref["proposals"], strict=True)
    )
    assert s["changed_top16_sets"] == sum(
        sorted(v) != sorted(b)
        for row, ref in zip(trace, traces["bf16"], strict=True)
        for v, b in zip(row["candidates"], ref["candidates"], strict=True)
    )
    assert s["shorter_prefixes"] == sum(x < y for x, y in zip(lens, base, strict=True))
    assert s["longer_prefixes"] == sum(x > y for x, y in zip(lens, base, strict=True))
    i = 0
    for n in s["nonoverlap_commits"]:
        assert n == 1 + lens[i]
        i += n
    assert i >= len(lens) and i + s["unscored_tail"] == 24
    print(
        arm,
        "prefix accepted",
        sum(lens),
        "unary",
        sum(unary),
        "scaled",
        sum(alt),
        "changed anchors",
        [(start + i, b, l) for i, (b, l) in enumerate(zip(base, lens, strict=True)) if b != l],
    )
print("PASS")
