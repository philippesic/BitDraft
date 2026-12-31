import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

D = Path(__file__).resolve().parent
S = D.parent / "short-parity"
sys.path.insert(0, str(S))
from grid import ALL, ENGINES, FIRSTS, MODELS, ROWS, location

assert __debug__
tag = sys.argv[1]
assert re.fullmatch("selector-cuda[0-9]+", tag)
folder = D / tag
traced = FIRSTS | {"long-2560", "long-4032"}
conditions = [(1, 4), (1, 6), (1, 16), (0, 4), (0, 6)]
repeats = Counter()
dispatch = Counter()
rows = {}
labels = {}
runners = set()


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_walk(r, w, y):
    for name in ("selector", "unary", "candidates", "decisions", "tie16"):
        assert len(r[name]) == w - 1
    assert len(r["ce"]) == len(y) and all(math.isfinite(z) and z >= 0 for z in r["ce"])
    assert r["covered"] == [t in r["candidates"][j] for j, t in enumerate(y)]
    for c, s, t in zip(r["candidates"], r["decisions"], r["selector"], strict=True):
        assert len(c) == len(set(c)) == len(s) == 16 and all(0 <= i < 202048 for i in c)
        assert all(map(math.isfinite, s)) and c[s.index(max(s))] == t


def check_cuda(m, k, a, w, fa, entry, logs):
    doc = read(folder / f"{m}-{k}-{fa}-{w}.json")
    assert doc["model"] == saved["models"][m] and doc["fixture"] == entry["hashes"][str(w)]
    assert (doc["key"], doc["width"], doc["fa"]) == (k, w, fa)
    rs = doc["records"]
    assert [r["mode"] for r in rs] == ([2, 1, 0] if k in traced else [1])
    main = next(r for r in rs if r["mode"] == 1)
    for r in rs:
        check_walk(r, w, labels[k][: w - 1])
        trace = r["mode"]
        t = int(trace != 0)
        expected = f"trace a={a} w={w} fa={fa} mode={trace} fc={t * a} w1={t * 15} flash={5 * fa * t} softmax={5 * (1 - fa) * t} head={t} gate={t} top={t} score={2 * t} lattice={t} emb={t} verified={28 * (trace == 2)}"
        assert r["dispatch"] == expected == next(logs)
        dispatch["calls"] += 1
        dispatch[
            "after_execution" if trace == 2 else "before_execution" if trace else "no_callback"
        ] += 1
        dispatch["flash" if fa else "standard"] += 1
        if trace != 1:
            repeats["comparisons"] += 1
            for field in (
                "hidden",
                "logits",
                "lattice",
                "selector",
                "unary",
                "ce",
                "tie16",
                "covered",
                "output",
                "candidates",
            ):
                repeats[field + "_changed"] += int(r[field] != main[field])
    rows["cuda" if fa else "plain", m, w, k] = main


assert sha(S / "SHA256SUMS") == "f5a7e6d332abca671f53582472f5dd8f912a71fcf8509dcb16c228c4ca6cc07b"
assert sha(D / "index.json") == "8ede5ed3199d05e0a41631651610bc54d78b8732f4b3ebf4d4000302b72fa516"
index = read(D / "index.json")
saved = read(S / "full.json")
for model in MODELS:
    done = read(folder / f"{model}.done")
    assert done["index"] == sha(D / "index.json") and done["tables"] == saved["tables"]
    assert done["phase"] == model and done["model"] == saved["models"][model]
    assert done["limit"] <= 14 << 30 and done["swap"] == 0
    assert done["calls"] == 345
    runners.add(done["runner"])
    log = (folder / f"{model}.log").read_text()
    trace_lines = iter(re.findall(r"^trace .*", log, re.M))
    geometry = [
        (int(k.split("-")[1]), w, fa)
        for k in ALL
        for fa, w in conditions
        for _ in range(3 if k in traced else 1)
    ]
    for field, expected in (
        ("n_seq_max", [1] * len(geometry)),
        ("n_ctx", [((a + w + 64 + 255) // 256) * 256 for a, w, _ in geometry]),
        ("n_batch", [max(256, a) for a, _, _ in geometry]),
        ("n_ubatch", [max(256, a) for a, _, _ in geometry]),
    ):
        values = re.findall(r"llama_context: " + field + r" += ([0-9]+)", log)
        assert list(map(int, values)) == expected, field
    assert re.findall(r"flash_attn += (enabled|disabled)", log) == [
        "enabled" if fa else "disabled" for _, _, fa in geometry
    ]
    assert log.count("set_causal_attn: value = 0") == 345
    assert len(re.findall(r"flash_attn += enabled", log)) == 207
    assert len(re.findall(r"flash_attn += disabled", log)) == 138
    for pattern in (
        r"w1ax.private_head bool += true",
        "selector rank = 256, top-k = 16",
        "observed result_output MUL_MAT CUDA0 202048x4x1 src=output.weight",
        "observed inp_noise_embd GET_ROWS CUDA_Host 6656x4x1 src=token_embd.weight",
        "observed dflash2_lattice RESHAPE CUDA0 6656x4x1",
        "TOP_K CUDA0 16x4x1 src=result_output",
        "using device CUDA0 .NVIDIA GeForce RTX 5080",
        "offloaded 6/6 layers to GPU",
        "bitdraft_dc limit=32 split_kv_cap=8 moe=0 fusion=off dc_w1ax=0",
        "W1A8 v2 admitted",
        r"type +q4_K: +21 tensors",
    ):
        assert re.search(pattern, log), pattern
    for w, tile in ((4, 4), (6, 3), (16, 4)):
        assert f"dc_tile width={w} tile={tile} type=q4_K" in log
    summary = re.findall(
        r"bitdraft_dc_summary limit=32 split_kv_cap=8 .*?fattn_split=(\d+)\(w>1:(\d+)\)", log
    )
    assert summary == [("1035", "1035")]
    dispatch["runtime_fa_splits"] += int(summary[0][0])
    for key in ALL:
        name, anchor = key.split("-")
        anchor = int(anchor)
        stream = index[name]
        entry = stream["entries"][key]
        labels[key] = entry["labels"]
        control = read(S / "control" / model / f"{key}.json")
        info = control["info"]
        assert (info["key"], info["anchor"], info["token"], info["labels"], info["overlap"]) == (
            key,
            anchor,
            entry["token"],
            labels[key],
            0,
        )
        assert (
            info["context"] == entry["hashes"]["16"]
            and info["capture"] == stream["capture"]
            and info["model"] == done["model"]
        )
        for engine in ENGINES:
            rows[engine, model, 16, key] = control[engine]
            for width in (4, 6):
                record = read(location(S / "original", model, engine, key, width))
                assert record["info"] == info and record["fixture"] == entry["hashes"][str(width)]
                check_walk(record, width, labels[key][: width - 1])
                rows[engine, model, width, key] = record
        for flash, width in conditions:
            check_cuda(model, key, anchor, width, flash, entry, trace_lines)
    assert next(trace_lines, None) is None
assert len(runners) == 1 and len(labels) == 59
assert dispatch["calls"] == 690 and repeats["comparisons"] == 100

groups = {n: [k for k in ALL if k.startswith(n + "-")] for n in ROWS}
groups.update(
    thinking=groups["leaves"] + groups["long"],
    interior=[k for k in ALL if k not in FIRSTS],
    disjoint5=[
        k
        for k in ALL
        if k.startswith("long")
        or k in FIRSTS
        or k.startswith("padded")
        and (int(k.split("-")[1]) - 2049) % 5 == 0
    ],
    full15=[k for k in ALL if len(labels[k]) == 15],
    omit2560=[k for k in ALL if k != "long-2560"],
)


def prefix(seq, y):
    return next((i for i, v in enumerate(y) if seq[i] != v), len(y))


def stats(e, w, d):
    out = {}
    pairs = {k: [] for k in ALL}
    for m in MODELS:
        pred = [rows[e, m, w, k] for k in ALL]
        p, u, c = [], [], []
        for k, r in zip(ALL, pred, strict=True):
            y = labels[k][:d]
            p.append(prefix(r["selector"], y))
            u.append(prefix(r["unary"], y))
            c.append(prefix(r["covered"], [True] * d))
            assert p[-1] <= c[-1]
            pairs[k].append(p[-1])
        out[m] = dict(
            prefix=sum(p),
            unary=sum(u),
            ceiling=sum(c),
            first=sum(i > 0 for i in p),
            hist=[p.count(i) for i in range(d + 1)],
            missing=sum(i == j < d for i, j in zip(p, c, strict=True)),
            tie16=sum(sum(r["tie16"][:d]) for r in pred),
            ce=mean(z for r in pred for z in r["ce"][:d]),
        )
    gain = sum(b - a for a, b in pairs.values())
    changed = {k: v for k, v in pairs.items() if v[0] != v[1]}
    assert out["step2"]["prefix"] - out["raw"]["prefix"] == gain
    reduced = {k: gain - (b - a) for k, (a, b) in pairs.items()}
    out.update(
        gain=gain,
        changes=changed,
        leave_one_range=[min(reduced.values()), max(reduced.values())],
        leave_one_changed={k: reduced[k] for k in changed},
        wins=sum(b > a for a, b in pairs.values()),
        losses=sum(a > b for a, b in pairs.values()),
        subsets={n: [sum(pairs[k][i] for k in g) for i in (0, 1)] for n, g in groups.items()},
    )
    out["equal_stream_gain"] = mean(
        (out["subsets"][n][1] - out["subsets"][n][0]) / len(groups[n]) for n in ROWS
    )
    if e in ENGINES:
        original = saved["results"][str(d)][str(w)]["all"][e]
        assert all(original[f] == out[f] for f in ("gain", "changes", "equal_stream_gain"))
        for m in MODELS:
            assert all(original[m][z] == v for z, v in out[m].items())
    return out


def agreement(left, right, d):
    result = {}
    for m in MODELS:
        diffs = {}
        walks = hits = 0
        for k in ALL:
            a, b = (rows[e, m, w, k]["selector"][:d] for e, w in (left, right))
            pair = [prefix(s, labels[k][:d]) for s in (a, b)]
            if pair[0] != pair[1]:
                diffs[k] = pair
            walks += a == b
            hits += sum(i == j for i, j in zip(a, b, strict=True))
        result[m] = dict(
            equal_prefix=len(ALL) - len(diffs),
            equal_walk=walks,
            equal_tokens=hits,
            differences=diffs,
        )
    return result


def margin(e, w, k, d):
    rs = [rows[e, m, w, k] for m in MODELS]
    y = labels[k][:d]
    pair = [prefix(r["selector"], y) for r in rs]
    j = min(pair)
    out = dict(prefix=pair)
    if j < d:
        out.update(slot=j + 1, target=y[j], choices=[])
        for r in rs:
            c = r["candidates"][j]
            s = r["decisions"][j]
            value = None
            if y[j] in c:
                i = c.index(y[j])
                value = s[i] - max(s[:i] + s[i + 1 :])
            out["choices"].append(
                dict(selected=r["selector"][j], unary=r["unary"][j], target_margin=value)
            )
    return out


report = dict(
    dispatch=dispatch,
    repeats=repeats,
    subsets={n: len(g) for n, g in groups.items()},
    scores={},
    agreement={},
    margins={},
)
for w, d in ((4, 3), (6, 3), (6, 5), (16, 3), (16, 5)):
    name = f"w{w}d{d}"
    engines = [*ENGINES, "cuda"] + ([] if w == 16 else ["plain"])
    result = report["scores"][name] = {e: stats(e, w, d) for e in engines}
    comp = report["agreement"][name] = {}
    for e in engines:
        if e != "cuda":
            left, right = result["cuda"]["changes"], result[e]["changes"]
            both = sorted(set(left) & set(right))
            comp[e] = dict(
                agreement(("cuda", w), (e, w), d),
                both_changed=both,
                same_delta=[
                    k for k in both if left[k][1] - left[k][0] == right[k][1] - right[k][0]
                ],
            )
    if w < 16 and d == w - 1:
        comp["cuda16"] = agreement(("cuda", w), ("cuda", 16), d)
        if d == 3:
            comp["cuda6"] = agreement(("cuda", 4), ("cuda", 6), d)
        changed = set().union(*(set(result[e]["changes"]) for e in engines))
        report["margins"][name] = {
            k: {e: margin(e, w, k, d) for e in engines} for k in sorted(changed | {"long-2560"})
        }
print(json.dumps(report, indent=2, allow_nan=False))
