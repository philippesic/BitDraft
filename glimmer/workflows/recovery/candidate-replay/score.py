import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INDEX = ROOT.parent / "selector-cuda/index.json"
KEYS = [
    f"{s}-{a}"
    for s, starts in (
        ("leaves", range(147, 151)),
        ("padded", range(2049, 2072)),
        ("long", range(2048, 4033, 64)),
    )
    for a in starts
]
ORDER = [(k, w) for k in reversed(KEYS) for w in (4, 6)]


def fingerprint(rows):
    data = [
        [
            k,
            w,
            *[
                rows[k, w][field]
                for field in ("hidden", "anchor", "logits", "lattice", "selector", "unary")
            ],
        ]
        for k, w in ORDER
    ]
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def read_arm(folder, arm):
    text = (folder / f"{arm}.log").read_text()
    for tag in (
        "W1A8 v2 admitted (variant=dflash2, profile=dflash2_ffn15, layers=5, n_embd=6656, n_ff=19968)",
        "using device CUDA0 (NVIDIA GeForce RTX 5080)",
        "offloaded 6/6 layers to GPU",
        "bitdraft_dc limit=32 split_kv_cap=8 moe=0 fusion=off dc_w1ax=0",
        "set_causal_attn: value = 0",
        "set_embeddings_nextn: value = 1, masked = 0",
        "fattn_split=590(",
    ):
        assert tag in text, tag
    assert re.search(r"type +q4_K: +21 tensors", text)
    assert len(re.findall(r"w1ax.bits u32 += 8\n", text)) == 15
    assert len(re.findall(r"llama_context: flash_attn += enabled", text)) == 1
    assert len(re.findall(r"llama_context: n_ctx += 4352", text)) == 1
    for v in (0, 1):
        assert text.count(f"set_embeddings: value = {v}") == 59
    traces = [s for s in text.splitlines() if s.startswith("trace ")]
    rows = [json.loads(s) for s in (folder / f"{arm}.jsonl").read_text().splitlines()]
    assert [(r["key"], r["width"]) for r in rows] == ORDER
    for (k, w), r, line in zip(ORDER, rows, traces, strict=True):
        a = int(k.split("-")[1])
        post = int(k in ("leaves-147", "padded-2066", "long-4032"))
        add = a if w == 4 else 0
        n = (27 + int(w == 4)) * post
        assert r["verified"] == n and r["added"] == add
        assert line == (
            f"trace a={a} w={w} fa=1 mode={1 + post} fc={add} w1=15 flash=5 softmax=0 "
            f"head=1 gate=1 top=1 score=2 lattice=1 emb=1 verified={n}"
        )
        assert len(r["selector"]) == len(r["unary"]) == w - 1
        assert [
            ids[s.index(max(s))] for ids, s in zip(r["candidates"], r["decisions"], strict=True)
        ] == r["selector"]
    assert [sum(r[k] for r in rows) for k in ("init", "sent", "added", "verified")] == [
        1,
        6253,
        145254,
        165,
    ]
    return dict(zip(ORDER, rows, strict=True))


def decision(r, entry):
    assert r["fixture"] == entry["hashes"][str(r["width"])]
    for i, got in enumerate(r["selector"]):
        y = entry["labels"][i]
        if got != y:
            ids, scores = r["candidates"][i], r["decisions"][i]
            margin = scores[ids.index(y)] - max(scores) if y in ids else None
            return dict(
                prefix=i,
                first_miss=dict(
                    slot=i + 1,
                    expected=y,
                    selected=got,
                    unary=r["unary"][i],
                    covered=y in ids,
                    margin=margin,
                ),
            )
    return dict(prefix=r["width"] - 1, first_miss=None)


def summary(panel):
    def counts(arm):
        return Counter(v[arm]["prefix"] for v in panel.values())

    raw, cand = counts("raw"), counts("candidate")
    a, b = [sum(i * n for i, n in hist.items()) for hist in (raw, cand)]
    deltas = [v["delta"] for v in panel.values()]
    loo = [b - a - d for d in deltas]
    return dict(
        n=len(panel),
        raw=a,
        candidate=b,
        delta=b - a,
        wins=sum(d > 0 for d in deltas),
        losses=sum(d < 0 for d in deltas),
        ties=deltas.count(0),
        leave_one_out=[min(loo), max(loo)],
        raw_prefix_histogram=raw,
        candidate_prefix_histogram=cand,
    )


def score(folder):
    assert (
        __debug__
        and hashlib.sha256(INDEX.read_bytes()).hexdigest()
        == "8ede5ed3199d05e0a41631651610bc54d78b8732f4b3ebf4d4000302b72fa516"
    )
    index = json.loads(INDEX.read_bytes())
    receipt = json.loads((folder / "receipt.json").read_bytes())
    assert receipt["candidate"] == (folder / "pin").read_text().strip()
    arms = {arm: read_arm(folder, arm) for arm in ("raw", "candidate")}
    control = fingerprint(arms["raw"])
    assert control == "1180a9b937bfc23db3ccc2bfbaf7a8a9758724ff3e83ed3c88dc66b0ec5dd59b", (
        "raw control drift"
    )
    print("raw fingerprint", control)
    results = {}
    for w in (4, 6):
        panel = {}
        for k in KEYS:
            stream = k.split("-")[0]
            entry = index[stream]["entries"][k]
            row = {arm: decision(data[k, w], entry) for arm, data in arms.items()}
            row["delta"] = row["candidate"]["prefix"] - row["raw"]["prefix"]
            panel[k] = row
        overall = summary(panel)
        assert overall["raw"] == {4: 110, 6: 152}[w]
        streams = {
            s: summary({k: v for k, v in panel.items() if k.startswith(s + "-")}) for s in index
        }
        for s, p in [("all", overall), *streams.items()]:
            print(
                f"d{w - 1} {s:6} {p['raw']} -> {p['candidate']} ({p['delta']:+d}) "
                f"W/L/T {p['wins']}/{p['losses']}/{p['ties']} omit one {p['leave_one_out']}"
            )
        for k, row in panel.items():
            row["without"] = overall["delta"] - row["delta"]
            if row["delta"]:
                print(
                    k,
                    row["raw"]["prefix"],
                    "->",
                    row["candidate"]["prefix"],
                    "without",
                    row["without"],
                )
        results[f"d{w - 1}"] = dict(overall=overall, streams=streams, starts=panel)
    return results


if __name__ == "__main__":
    folder = ROOT / sys.argv[1]
    result = score(folder)
    with (folder / "scores.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
