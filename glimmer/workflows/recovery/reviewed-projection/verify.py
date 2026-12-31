from __future__ import annotations

import re
import sys

import reviewed_input as reader
import torch
from check import check_trace
from geometry import tails
from glimmer_writer.codec import encoded_byte_size
from prepare import SUITES, prepare
from replay import PLAN_PIN, code, compare_short
from scoring import ARMS
from source_rows import HERE, MODES, SHORT_REF, reopen

from bitdraft.io import canonical_json, read_json, sha256_file


def witness(record, n, inclusive=False):
    assert record["forwards"] == n == len(record["hidden"])
    assert record["rotary"] == record["sdpa"] == 5 * n
    assert record["mask_override"] == (n if inclusive else 0)
    assert all(re.fullmatch("[a-f0-9]{64}", x) for x in record["hidden"])


def check_arm_set(ex, row, inclusive=False):
    assert (
        row["meta"] == ex.meta
        and row["sealed_exact"] is False
        and row["visible_positions"] == ex.anchors[-1]
    )
    assert set(row["traces"]) == set(row["drift"]) == set(row["scores"]) == set(ARMS)
    assert row["fc_calls"] == dict(bf16=2, original=1, q4_k=1)
    n = len(ex.anchors) * len(ARMS)
    witness(row["witness"], n + 2, inclusive)
    assert row["witness"]["hidden"][0] == row["witness"]["hidden"][1]
    assert row["counts"] == dict(norm=n, fc_bypass=n, conv=10 * n, head=n, selector=n)
    for key, width in [("int8", 6656), ("raw_int8", 33280)]:
        record = row["codec"][key]
        assert record["source_bytes"] == 2 * width * len(ex.tokens)
        assert record["bytes"] == encoded_byte_size(len(ex.tokens), width)
    for k in ARMS:
        s = row["scores"][k]
        check_trace(ex, row["traces"][k], row["traces"]["bf16"], s)
        for field in ("changed_inputs", "before_norm", "after_norm"):
            assert (row["drift"][k][field] == 0) == (k == "bf16")
        for r in row["traces"][k]:
            assert len(r["proposals"]) == len(r["gold"]) == len(r["candidates"]) == len(r["unary"])
            assert all(0 <= i < 202048 for i in r["unary"])
    check_trace(ex, row["traces"]["q4_k"], row["traces"]["original"], row["q4_vs_original"])


def check_row(ex, row):
    check_arm_set(ex, row)
    w = row["future_probe"]
    witness(w, len(ARMS) + 2)
    assert w["hidden"] == row["witness"]["hidden"][: len(ARMS) + 2]
    for a, t in zip(tails(ex), row["tails"], strict=True):
        assert t["anchor"] == a and t["first_visible"] == a - 2047 and t["last_position"] == a + 15
        assert t["gold"] == ex.tokens[a + 1 : a + 16].tolist()
        assert len(t["gold"]) == len(t["proposals"]) == len(t["candidates"]) == len(t["unary"])
        assert all(
            v in c and len(set(c)) == 16
            for v, c in zip(t["proposals"], t["candidates"], strict=True)
        )
        witness(t["witness"], 3)
        x, y, z = t["witness"]["hidden"]
        assert x == y and x != z
    boundary = ex.anchors[-1] + 15 >= 2048
    assert ("boundary_delta" in row) == ("hf_inclusive" in row) == boundary
    if boundary:
        other = row["hf_inclusive"]
        check_arm_set(ex, other, True)
        assert other["codec"] == row["codec"] and other["drift"] == row["drift"]
        for key in ARMS:
            check_trace(ex, other["traces"][key], row["traces"][key], row["boundary_delta"][key])


def verify(name):
    if not __debug__ or not re.fullmatch("[a-zA-Z0-9_-]+", name):
        raise ValueError("assertions and local result name required")
    path = HERE / (name + ".json")
    result = read_json(path)
    assert canonical_json(result) == path.read_bytes()
    assert result["schema"] == "reviewed-projection-v1" and result["batch"] == 1
    assert (
        result["synthetic"] is True
        and result["isolation_certified"] is result["training_approved"] is False
    )
    assert result["mask"] == "abs(q-k)<2048" and result["sensitivity"] == "abs(q-k)<=2048"
    assert result["code"] == code() and result["reference"] == sha256_file(SHORT_REF)
    assert result["plan"] == sha256_file(HERE / "plan.json") == PLAN_PIN
    ref = read_json(SHORT_REF)
    for k in (
        "bf16_operands",
        "original",
        "q4_k",
        "device",
        "torch",
        "cuda",
        "reduced",
        "packages",
    ):
        assert ref[k] == result[k]
    assert set(result["suites"]) == set(SUITES)
    plan = read_json(HERE / "plan.json")
    assert canonical_json(prepare()) == canonical_json(plan)
    counts = dict(primary=0, inclusive=0, poison=0, tail=0, sdpa=0, anchors=0, positions=0)
    print("arms", *ARMS)
    for mode in MODES:
        for name in SUITES:
            suite = result["suites"][name]
            assert set(suite) == set(MODES)
            entries = [e for e in plan[name] if e["meta"]["mode"] == mode]
            for row, entry in zip(suite[mode], entries, strict=True):
                ex = reopen(reader.WRITER / "synthetic" / name, entry, True)
                assert entry["alignment"] == row["alignment"]
                check_row(ex, row)
                if name == "short02":
                    compare_short(row, ref)
                n = len(ex.anchors)
                counts["primary"] += n * 5
                counts["anchors"] += n
                counts["positions"] += len(ex.tokens)
                counts["poison"] += row["future_probe"]["forwards"]
                counts["tail"] += sum(t["witness"]["forwards"] for t in row["tails"])
                counts["sdpa"] += (
                    row["witness"]["sdpa"]
                    + row["future_probe"]["sdpa"]
                    + sum(t["witness"]["sdpa"] for t in row["tails"])
                )
                print(
                    name,
                    ex.meta["index"],
                    mode,
                    n,
                    row["scores"]["bf16"]["slots"],
                    "raw_rel",
                    row["raw_prefix_vs_record_hidden_rel_l2"],
                )
                for k in ARMS:
                    s = row["scores"][k]
                    print(
                        k,
                        "first",
                        s["by_anchor"][0],
                        "depth1",
                        s["surviving"][0],
                        "sum",
                        s["prefix_matches"],
                        "shorter/longer",
                        s["shorter_prefixes"],
                        s["longer_prefixes"],
                        "changed",
                        s["changed_proposals"],
                    )
                if "boundary_delta" in row:
                    other = row["hf_inclusive"]
                    counts["inclusive"] += n * 5
                    counts["sdpa"] += other["witness"]["sdpa"]
                    print(
                        "inclusive sums",
                        [other["scores"][k]["prefix_matches"] for k in ARMS],
                        "proposals changed",
                        [row["boundary_delta"][k]["changed_proposals"] for k in ARMS],
                        "prefixes changed",
                        [len(row["boundary_delta"][k]["changes"]) for k in ARMS],
                    )
    assert counts == dict(
        primary=985, inclusive=455, poison=63, tail=12, sdpa=7695, anchors=197, positions=11264
    )
    assert not torch.cuda.is_initialized()
    print("PASS", counts, sha256_file(path))


if __name__ == "__main__":
    verify(*sys.argv[1:])
