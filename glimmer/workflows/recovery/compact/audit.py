import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

from compact import HERE, NV, Q4, SRC, TARGETS, chunks, guard, open_gguf, save, sha


def group(k):
    if "selector" in k:
        return "selector"
    if "norm" in k:
        return "norm"
    if "conv" in k:
        return "conv"
    if k.startswith("fc."):
        return "fusion"
    if k in TARGETS or ".self_attn." in k:
        return "attention"
    if "packed" in k:
        return "packed"
    if ".w1" in k:
        return "affine"
    assert ".mlp." in k or ".ffn_" in k, k
    return "ffn"


def totals(path, sizes):
    total = path.stat().st_size
    sizes["overhead"] = total - sum(sizes.values())
    assert sizes["overhead"] > 0
    return {"file_bytes": total, "sha256": sha(path), "components": dict(sizes)}


def meta():
    with NV.open("rb") as f:
        data = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        header = f.tell()
    spans = sorted(
        (v["data_offsets"], k) for k, v in data.items() if k != "__metadata__"
    )
    end = 0
    sizes = Counter()
    for (a, b), k in spans:
        assert a == end and b > a
        end = b
        sizes[group(k)] += b - a
    assert end + header == NV.stat().st_size
    return totals(NV, sizes)


def inspect(path):
    sizes = Counter()
    tensors = {}
    fields = {}
    with open_gguf(path) as r, path.open("rb") as f:
        for k, v in r.fields.items():
            if not k.startswith("GGUF."):
                fields[k] = hashlib.sha256(v.raw_kv).hexdigest()
        if path not in (Q4, SRC):
            assert r.fields["general.quantization_version"].contents() == 2
        if path != Q4:
            bits = [
                v.contents() for k, v in r.fields.items() if k.endswith(".w1ax.bits")
            ]
            assert (
                bits == [8] * 15
                and r.fields["dflash.w1ax.private_head"].contents() is False
            )
        pos = r.data_offset
        for t in r.tensors:
            assert pos == t.data_offset
            pos += t.n_bytes
            h = hashlib.sha256()
            for buf in chunks(f, t.data_offset, t.n_bytes):
                h.update(buf)
            sizes[group(t.name)] += t.n_bytes
            tensors[t.name] = (t.shape.tolist(), t.tensor_type.name, h.hexdigest())
        assert pos == path.stat().st_size
    return totals(path, sizes), tensors, fields


def audit(out):
    rec = {"meta": meta()}
    rec["pilot"], pilot, pk = inspect(Q4)
    rec["source"], base, bk = inspect(SRC)
    assert len(base) == 121 and len(pilot) == 81
    assert set(pilot) - set(base) == {
        f"blk.{i}.ffn_{p}.weight" for i in range(5) for p in ("gate", "up", "down")
    }
    assert {k for k, t in pilot.items() if t[1] == "Q4_K"} == TARGETS | (
        set(pilot) - set(base)
    )
    common = set(pilot) & set(base)
    assert len(common) == 66
    for k in common:
        assert pilot[k][0] == base[k][0] + [1] * (4 - len(base[k][0]))
    rec["pilot_shared_field_differences"] = sorted(
        k for k in pk.keys() & bk.keys() if pk[k] != bk[k]
    )
    rec["pilot_missing_dflash_fields"] = sorted(
        k
        for k in bk.keys() - pk.keys()
        if k.startswith("dflash.") and ".w1ax." not in k
    )
    for kind in ("Q4_K", "Q6_K"):
        path = out / ("w1a8-" + kind + ".gguf")
        stat, tensors, fields = inspect(path)
        info = json.loads(path.with_suffix(".json").read_text())
        assert (
            stat["sha256"] == info["sha256"]
            and info["source"] == rec["source"]["sha256"]
        )
        assert set(fields) - set(bk) == {"general.quantization_version"}
        assert all(fields[k] == v for k, v in bk.items())
        assert set(base) == set(tensors)
        for k, t in tensors.items():
            if k in TARGETS:
                assert t[0] == base[k][0] and base[k][1] == "BF16" and t[1] == kind
            else:
                assert base[k] == t
        stat["preserved"] = dict(Counter(group(k) for k in set(base) - TARGETS))
        stat["preserved_fields"] = len(bk)
        stat["weight_relative_l2"] = {}
        for cat in ("attention", "fusion", "all"):
            parts = [
                v
                for k, v in info["converted"].items()
                if cat == "all" or group(k) == cat
            ]
            stat["weight_relative_l2"][cat] = math.sqrt(
                sum(x["squared_error"] for x in parts)
                / sum(x["squared_norm"] for x in parts)
            )
        stat["savings"] = {
            k: 1 - stat["file_bytes"] / rec[k]["file_bytes"]
            for k in ("meta", "pilot", "source")
        }
        if kind == "Q4_K":
            stat["different_from_pilot_outside_ffn"] = sorted(
                k for k in common if tensors[k][1:] != pilot[k][1:]
            )
        rec[kind] = stat
    print(json.dumps(rec, indent=2))
    save(out / "audit.json", rec)


if __name__ == "__main__":
    guard()
    out = Path(sys.argv[1])
    assert out.resolve().is_relative_to(HERE)
    audit(out)
