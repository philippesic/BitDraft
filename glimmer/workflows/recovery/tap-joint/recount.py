import hashlib
import json
import io
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np

assert __debug__
root = Path(sys.argv[1])


def read(p):
    return json.loads((root / p).read_bytes())


r = read("receipt.json")
fingerprints = read("fingerprints.json")
scores = read("scores.json")
interactions = read("interactions.json")
index = json.loads(Path("../selector-cuda/index.json").read_bytes())
ref = Path("../candidate-replay/replay-02")
src = json.loads((ref / "receipt.json").read_bytes())
for k in ("raw", "runner", "index", "tables"):
    assert r[k] == src[k]
assert (
    r["memory"]["max"] == 13 << 30 and r["memory"]["swap.max"] == r["memory"]["swap.current"] == 0
)
assert r["target_layers"] == [2, 14, 26, 38, 50] and r["hf_outputs"] == [1, 13, 25, 37, 49]
assert r["channels_per_layer"] == 6656
arms = {
    "raw": (),
    "zero2_14": (0, 1),
    "zero2_26": (0, 2),
    "zero14_26": (1, 2),
    "zero2_14_26": (0, 1, 2),
    "repeat2_14_26": (0, 1, 2),
}
assert r["masks"] == {name: [2 + 12 * i for i in taps] for name, taps in arms.items()}
assert r["control"] == fingerprints["raw"]
prior = Path("../tap-replay/tap-01")
prior_receipt = json.loads((prior / "receipt.json").read_bytes())
for k in (
    "raw",
    "runner",
    "index",
    "tables",
    "hf_outputs",
    "target_layers",
    "channels_per_layer",
    "offsets",
):
    assert r[k] == prior_receipt[k]
assert r["features"]["raw"] == prior_receipt["features"]["raw"]
assert r["features"]["repeat2_14_26"] == r["features"]["zero2_14_26"]
assert set(scores) == set(arms) == set(fingerprints) == set(r["features"])
streams = {
    "leaves": ("official-writer/synth1/raw", 3, range(147, 151)),
    "padded": ("fast-writer/synthetic/mixed01", 0, range(2049, 2072)),
    "long": ("fast-writer/synthetic/mixed01", 3, range(2048, 4033, 64)),
}
keys = [f"{s}-{n}" for s, (_, _, starts) in streams.items() for n in starts]
order = [(key, w) for key in reversed(keys) for w in (4, 6)]
labels = {}
offset = 0
for name, (location, num, starts) in streams.items():
    path = Path("..") / location / "rows" / f"{num:05d}" / "capture.safetensors"
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == index[name]["capture"]
        f.seek(0)
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        base = f.tell()
    raw = header["raw"]
    n, width = raw["shape"]
    assert width == 33280 and raw["dtype"] == "BF16" and header["tokens"]["dtype"] == "I64"
    assert r["offsets"][name] == offset
    offset += n
    tokens = np.memmap(path, "<i8", "r", base + header["tokens"]["data_offsets"][0], shape=n)
    for a in starts:
        key = f"{name}-{a}"
        labels[key] = tokens[a + 1 : a + 16].tolist()
        assert labels[key] == index[name]["entries"][key]["labels"]
        assert int(tokens[a]) == index[name]["entries"][key]["token"]
    x = np.memmap(path, "<u2", "r", base + raw["data_offsets"][0], shape=(n, width))
    for arm, taps in arms.items():
        h = hashlib.sha256()
        changed = Counter()
        used = max(starts)
        for start in range(0, n, 128):
            part = x[start : start + 128].astype("<u4") << 16
            for tap in taps:
                window = part[:, 6656 * tap : 6656 * (tap + 1)]
                changed[str(2 + 12 * tap)] += int(np.count_nonzero(window))
                window.fill(0)
            if start <= used < start + len(part):
                active = h.copy()
                active.update(part[: used - start])
            h.update(part)
        evidence = r["features"][arm][name]
        assert evidence == dict(
            rows=n,
            uploaded=used,
            feature_sha256=h.hexdigest(),
            uploaded_sha256=active.hexdigest(),
            changed=dict(changed),
        )
        if not taps:
            assert h.hexdigest() == index[name]["fp32"]
    assert len({v[name]["uploaded_sha256"] for v in r["features"].values()}) == 5
    print(
        name, n, "BF16 rows independently expanded and checked across all 6 arms,", used, "uploaded"
    )


def records(path):
    data = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(x["key"], x["width"]) for x in data] == order
    return dict(zip(order, data, strict=True))


def equivalent(a, b):
    for k in ("hidden", "logits", "anchor", "lattice", "selector", "unary", "fixture"):
        assert a[k] == b[k]
    for x, y, p, q in zip(
        a["candidates"], b["candidates"], a["decisions"], b["decisions"], strict=True
    ):
        assert dict(zip(x, p, strict=True)) == dict(zip(y, q, strict=True))


def walk(f, record, target, width):
    prev = 0
    previous = [0]
    h = hashlib.sha256()
    miss = None
    proposals = []
    for pos in range(width - 1):
        data = struct.unpack("<272f", f.read(1088))
        assert all(int(t) == t and 0 <= t < 202048 for t in data[:16])
        ids = list(map(int, data[:16]))
        assert len(set(ids)) == 16 and ids == record["candidates"][pos]
        current = sorted(range(16), key=ids.__getitem__)
        h.update(struct.pack("<16q", *sorted(ids)))
        matrix = [list(data[j : j + 16]) for j in range(16, 272, 16)]
        if pos == 0:
            assert matrix == [matrix[0]] * 16
        for i in previous:
            h.update(struct.pack("<16f", *(matrix[i][j] for j in current)))
        previous = current
        row = matrix[prev]
        assert row == record["decisions"][pos]
        prev = max(range(16), key=row.__getitem__)
        winner = ids[prev]
        proposals.append(winner)
        y = target[pos]
        if winner != y and miss is None:
            miss = dict(
                slot=pos + 1,
                expected=y,
                selected=winner,
                unary=record["unary"][pos],
                covered=y in ids,
                margin=(row[ids.index(y)] - row[prev] if y in ids else None),
            )
    assert h.hexdigest() == record["lattice"] and proposals == record["selector"]
    return dict(first_miss=miss, prefix=miss["slot"] - 1 if miss else width - 1)


archive = records(ref / "raw.jsonl")
prior_raw = records(prior / "raw.jsonl")
prior_scores = json.loads((prior / "scores.json").read_bytes())
singles = {}
for i in [2, 14, 26]:
    name = f"zero{i}"
    single = records(prior / f"{name}.jsonl")
    with (prior / f"{name}.packed").open("rb") as f:
        for key, w in order:
            observed = walk(f, single[key, w], labels[key], w)
            assert observed == prior_scores[name][str(w)]["starts"][key]["candidate"]
            singles[i, key, w] = observed["prefix"]
        assert not f.read(1)
print("354 archived single-mask calls independently decoded")
measured = {}
outcomes = {}
for arm in arms:
    measured[arm] = data = records(root / f"{arm}.jsonl")
    payload = []
    results = outcomes[arm] = {}
    with (root / f"{arm}.packed").open("rb") as f:
        for key, w in order:
            rec = data[key, w]
            assert rec["fixture"] == index[key.split("-")[0]]["entries"][key]["hashes"][str(w)]
            if arm == "raw":
                equivalent(rec, archive[key, w])
                equivalent(rec, prior_raw[key, w])
            else:
                assert rec["hidden"] != archive[key, w]["hidden"]
            if arm == "repeat2_14_26":
                equivalent(rec, measured["zero2_14_26"][key, w])
            payload.append(
                [
                    key,
                    w,
                    *[
                        rec[k]
                        for k in ("hidden", "anchor", "logits", "lattice", "selector", "unary")
                    ],
                ]
            )
            results[key, w] = walk(f, rec, labels[key], w)
        assert not f.read(1)
    assert (
        hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
        == fingerprints[arm]
    )
    for w in (4, 6):
        report = scores[arm][str(w)]
        assert set(report["starts"]) == set(keys)
        for k in keys:
            a, b = outcomes["raw"][k, w], results[k, w]
            assert report["starts"][k] == dict(raw=a, candidate=b, delta=b["prefix"] - a["prefix"])
        for s in ["all", *streams]:
            selected = [k for k in keys if s == "all" or k.startswith(s + "-")]
            raw = [outcomes["raw"][k, w]["prefix"] for k in selected]
            ablated = [results[k, w]["prefix"] for k in selected]
            pairs = list(zip(raw, ablated, strict=True))
            moves = Counter(
                (str(a + 1) if a < w - 1 else "full") + "->" + (str(b + 1) if b < w - 1 else "full")
                for a, b in pairs
            )
            d = sum(ablated) - sum(raw)
            omissions = [d + a - b for a, b in pairs]
            effects = {
                str(i): sum(singles[i, k, w] for k in selected) - sum(raw) for i in r["masks"][arm]
            }
            assert report["totals"][s] == dict(
                single_deltas=effects,
                additive=sum(effects.values()),
                residual=d - sum(effects.values()),
                n=len(pairs),
                raw=sum(raw),
                candidate=sum(ablated),
                raw_prefix_histogram=Counter(map(str, raw)),
                candidate_prefix_histogram=Counter(map(str, ablated)),
                delta=d,
                wins=sum(a < b for a, b in pairs),
                losses=sum(a > b for a, b in pairs),
                ties=sum(a == b for a, b in pairs),
                leave_one_out=[min(omissions), max(omissions)],
                movement=moves,
                slot1=ablated.count(0),
                full=ablated.count(w - 1),
                uncovered=sum(
                    not (results[k, w]["first_miss"] or {"covered": True})["covered"]
                    for k in selected
                ),
            )
            if arm.startswith("zero"):
                panel = interactions[arm][str(w)]
                losses = {}
                differences = []
                for key, (a, b) in zip(selected, pairs, strict=True):
                    values = {str(i): singles[i, key, w] - a for i in r["masks"][arm]}
                    difference = b - a - sum(values.values())
                    differences.append(difference)
                    if b < a and all(v >= 0 for v in values.values()):
                        losses[key] = b - a
                    assert panel["starts"][key] == dict(
                        single_deltas=values,
                        joint=b - a,
                        residual=difference,
                        new_loss=key in losses,
                    )
                assert panel["groups"][s] == dict(
                    new_losses=losses,
                    tokens_lost=-sum(losses.values()),
                    negative=sum(d < 0 for d in differences),
                    positive=sum(d > 0 for d in differences),
                )
    print(
        arm,
        "118 walks and lattice digests, first misses, totals and movement matched",
        fingerprints[arm],
    )
assert fingerprints["raw"] == "1180a9b937bfc23db3ccc2bfbaf7a8a9758724ff3e83ed3c88dc66b0ec5dd59b"
assert (
    len(set(fingerprints.values())) == 5
    and fingerprints["zero2_14_26"] == fingerprints["repeat2_14_26"]
)
assert scores["zero2_14_26"] == scores["repeat2_14_26"]
print(
    "OK 708 calls, 2832 proposal rows, raw vs replay-02 and tap-01, triple repeat, 18 feature digest pairs, all single sums and residuals"
)


def rejected(fn, *args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise ValueError("negative control passed")


key, w = order[0]
rec = measured["raw"][key, w]
with (root / "raw.packed").open("rb") as f:
    block = bytearray(f.read(1088 * (w - 1)))
walk(io.BytesIO(block), rec, labels[key], w)
block[-4] ^= 1
rejected(walk, io.BytesIO(block), rec, labels[key], w)
rejected(equivalent, rec, measured["zero2_14_26"][key, w])
rejected(equivalent, measured["zero2_14_26"][key, w], measured["zero14_26"][key, w])
print("Rejected a one-bit lattice mutation, a masked baseline and a mismatched repeat")
for arm in arms:
    print(
        arm,
        "slot 1 misses with label in top 16 by width",
        [
            sum(
                m is not None and m["slot"] == 1 and m["covered"]
                for m in (outcomes[arm][k, w]["first_miss"] for k in keys)
            )
            for w in (4, 6)
        ],
    )
