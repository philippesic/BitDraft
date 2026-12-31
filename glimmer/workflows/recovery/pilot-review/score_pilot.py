import gc
import sys
from dataclasses import replace
from itertools import takewhile
from pathlib import Path

import measure
import pilot
import torch
from geometry import alignment
from scoring import ARMS, score

from bitdraft.io import canonical_json, read_json, sha256_bytes, sha256_file

HERE = Path(__file__).resolve().parent
plan = HERE / "bound.json"
receipt = HERE / "diagnostic.json"
action, audit, review, screen, complete, expected = sys.argv[1:]
assert pilot.screen is measure.screen and callable(pilot.screen.operands)
assert pilot.screen.check_raw.__module__ == "diagnose"
assert Path(sys.modules["diagnose"].__file__).parent != HERE
if action == "test":
    assert not torch.cuda.is_initialized()
    assert pilot.HERE.name == "reviewed-projection"
    assert Path(measure.__file__).parent.name == "block-width"
    print("offline imports verified")
    raise SystemExit
pins = pilot.reader.Pins(audit, review, screen, complete, 0, 2)
if action == "bind":
    payload = pilot.bind_reviewed("pilot01", "review-v1", pins)
    assert not torch.cuda.is_initialized()
    with plan.open("xb") as f:
        f.write(payload)
    print("plan", sha256_bytes(payload))
    raise SystemExit
payload = plan.read_bytes()
doc, examples = pilot.open_request(payload, expected, fixture=False)
assert (
    doc["pins"] == pilot.asdict(pins) and doc["name"] == "pilot01" and doc["review"] == "review-v1"
)
modes = ["greedy_prefix", "sampled_label_agreement"]
assert [e.meta["mode"] for e in examples] == modes


def body_example(ex):
    path = pilot.reader.WRITER / "runs/pilot01/rows" / f"{ex.meta['index']:05d}" / "record.json"
    raw = path.read_bytes()
    assert sha256_bytes(raw) == ex.meta["record_sha256"]
    from bitdraft.io import parse_json

    reasoning, reply = parse_json(raw.decode())["messages"]
    assert reasoning["kind"] == "reasoning" and reply["kind"] == "user"
    assert ex.anchors[-1] + 15 < reasoning["content"][1]
    begin, end = reply["content"]
    assert ex.meta["prompt"] < begin < begin + 47 <= end <= len(ex.tokens)
    return replace(ex, anchors=range(begin, begin + 32))


bodies = [body_example(ex) for ex in examples]
if action == "confirm":
    assert pilot.bind_reviewed("pilot01", "review-v1", pins) == payload
    print("confirmed", sha256_bytes(payload))
    raise SystemExit
if action == "score":
    assert not receipt.exists()
    result = pilot.score_reviewed(payload, expected)
    gc.collect()
    torch.cuda.empty_cache()
    with torch.inference_mode():
        model, emb, head = pilot.load(torch.cat([e.tokens for e in examples]))
        weights, hashes = pilot.screen.operands(model.fc)
        assert hashes == result["bf16_operands"] and not model.training
        fc = model.fc
        result["body"] = {}
        result["body_widths"] = {}
        off = 0
        result["widths"] = {}
        for ex, body, mode in zip(examples, bodies, modes, strict=True):
            end = off + len(ex.tokens)
            model.fc = fc
            position = alignment(body)
            report = pilot.diagnose(body, model, emb[off:end], emb[-1:], head, weights)
            report["alignment"] = position
            for arm in ARMS:
                current = report["scores"][arm]
                recounted = score(
                    report["traces"][arm],
                    report["traces"]["bf16"],
                    len(ex.tokens) - body.anchors.start,
                )
                assert current | {"unscored_tail": recounted["unscored_tail"]} == recounted
                report["scores"][arm] = recounted
            pilot.check_row(body, report)
            result["body"][mode] = [report]
            model.fc = torch.nn.Identity()
            result["body_widths"][mode] = measure.replay(
                body, report, model, emb[off:end], emb[-1:], head, weights
            )
            result["widths"][mode] = measure.replay(
                ex, result["reports"][mode][0], model, emb[off:end], emb[-1:], head, weights
            )
            off = end
            print("verified_width", mode)
        assert off + 1 == len(emb)
        torch.cuda.synchronize()
        result["peak_both_mib"] = torch.cuda.max_memory_allocated() // 2**20
    with receipt.open("xb") as f:
        f.write(canonical_json(result))
else:
    assert action == "verify" and not torch.cuda.is_initialized()
    result = read_json(receipt)
assert result["plan"] == doc and result["plan_sha256"] == expected
assert result["synthetic"] is result["training_approved"] is result["isolation_certified"] is False
for name, pin in result["code"].items():
    assert sha256_file(pilot.HERE / name) == pin
for items, section, keys in [(examples, "reports", "widths"), (bodies, "body", "body_widths")]:
    for ex, mode in zip(items, modes, strict=True):
        (prior,) = result[section][mode]
        assert prior["alignment"] == alignment(ex)
        pilot.check_row(ex, prior)
        row = result[keys][mode]
        for width in [4, 6, 16]:
            assert row["counts"][f"{width}/{width}"]["forward"] == len(ex.anchors) * len(ARMS)
            for arm in ARMS:
                lengths = []
                for anchor, t in zip(ex.anchors, row["traces"], strict=True):
                    gold = ex.tokens[anchor + 1 : anchor + width].tolist()
                    assert t["anchor"] == anchor and t["gold"][: width - 1] == gold
                    key = "full" if width == 16 else f"actual{width}"
                    v = t["arms"][arm][key]
                    assert len(v["proposals"]) == len(gold)
                    assert all(
                        token in ids and len(set(ids)) == 16
                        for token, ids in zip(v["proposals"], v["candidates"], strict=True)
                    )
                    lengths.append(
                        sum(
                            1
                            for _ in takewhile(
                                lambda pair: pair[0] == pair[1],
                                zip(gold, v["proposals"], strict=True),
                            )
                        )
                    )
                if width == 16:
                    assert lengths == prior["scores"][arm]["by_anchor"]
                print(section, mode, width, arm, len(lengths), sum(lengths), lengths[0])
print("diagnostic_verified", sha256_file(receipt))
