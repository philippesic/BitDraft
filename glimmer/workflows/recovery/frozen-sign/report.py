import json
import math
import statistics
import sys
from pathlib import Path

from budget import MiB, V, budget, official
from control import GROUPS, TINY, account
from pilot import CAP, TIMED, WARMUP, plan, sources

PROJECTIONS = {f"blocks.{i}.{k}" for i in range(5) for k in ("gate", "up", "down")}


def check_audit(audit):
    assert audit["before"] == audit["after"] and set(audit["before"]) == PROJECTIONS
    assert len(set(audit["before"].values())) == 15
    assert all(len(bytes.fromhex(s)) == 32 for s in audit["before"].values())
    assert audit["sign_states"] == audit["sign_gradients"] == 0
    assert audit["optimizer_states"] == 72
    groups = audit["groups"]
    assert set(groups) == set(GROUPS)
    names = set()
    for k, g in groups.items():
        assert g["lr"] == 1e-5 and len(g["changed"]) == GROUPS[k]
        assert min(g["changed"].values()) > 0 and sum(g["changed"].values()) <= g["scalars"]
        names.update(g["changed"])
    assert len(names) == 72
    assert sum(g["scalars"] for g in groups.values()) * 4 == audit["live"]["parameters"]
    return names


def check_tiny(blob, device):
    assert blob["plan"] == plan() and blob["sources"] == sources()
    t = blob["tiny"]
    assert t["device"] == device and t["geometry"] == TINY.to_dict()
    assert t["per_projection_calls"] == [4, 3] and t["mutation_rejected"]
    names = check_audit(t["audit"])
    diffs = t["max_abs"]
    assert set(diffs) == {"hidden", "logits", "loss"} | {
        f"{tag}.{n}" for tag in ("grad", "updated") for n in names
    }
    assert set(diffs.values()) == {0.0}


def report(cpu, gpu):
    check_tiny(cpu, "cpu")
    check_tiny(gpu, "cuda")
    d = gpu["device"]
    assert "5080" in d["gpu"] and d["free"] >= CAP + 1024 * MiB and d["precision"] == "ieee"
    f = gpu["full"]
    assert f["blocks"] == 5 and f["geometry"] == official.to_dict()
    assert (
        f["mask"] == 201818 and f["vocab"] == V == 202048 and f["vocab_dtype"] == "torch.bfloat16"
    )
    assert f["projection_bits"] == [8] * 15
    assert f["anchors"] == list(range(241, 257)) and f["features"] == [272, 33280]
    assert f["distinct"] == 30 and f["labels"] == 240
    assert f["warmup"] == WARMUP and f["timed"] == TIMED
    assert f["updates"] == len(f["steps"]) == WARMUP + TIMED
    assert f["clocks"]["observed_labels"] == f["updates"] * 240
    assert set(f["calls"]) == PROJECTIONS and all(
        c == [f["updates"]] * 2 for c in f["calls"].values()
    )
    assert not f["ooms"]
    for s in f["steps"]:
        assert s["chunks"] == [[128, V], [112, V]]
        assert all(math.isfinite(s[k]) and s[k] > 0 for k in ("seconds", "loss", "norm"))
    audit = f["audit"]
    check_audit(audit)
    live = audit["live"]
    assert (
        live == account()
        and live["signs"] == 15 * 6656 * 19968
        and live["parameters"] == 680202 * 4
    )
    assert f["resident"] == [live["frozen"] + live["signs"], live["parameters"]]
    groups = audit["groups"]
    original = budget(official)
    for k, g in groups.items():
        assert g["scalars"] * 4 == original["trainable"][k]
    samples = f["steps"][WARMUP:]
    seconds = [s["seconds"] for s in samples]
    rate = TIMED * 240 / sum(seconds)
    assert rate == f["labels_per_s"]
    phases = dict(
        tiny=[gpu["tiny_peak"]],
        setup=[f["setup"]],
        warmup=[s["memory"] for s in f["steps"][:WARMUP]],
        timed=[s["memory"] for s in samples],
        post_audit=[f["post_audit"]],
    )
    peaks = {}
    for phase, measurements in phases.items():
        assert all(
            m["allocated"] <= m["peak_allocated"] <= m["peak_reserved"] <= CAP for m in measurements
        )
        peaks[phase] = {
            k: max(m["peak_" + k] for m in measurements) / MiB for k in ("allocated", "reserved")
        }
    return dict(
        steps=f["updates"],
        timing=dict(
            labels_per_s=rate,
            mean_ms=1000 * statistics.mean(seconds),
            median_ms=1000 * statistics.median(seconds),
            ms=[s * 1000 for s in seconds],
        ),
        measured_peak_mib=peaks,
        payload_mib={k: v / MiB for k, v in live.items()},
        payload_total_mib=sum(live.values()) / MiB,
        saved_gib=(original["total"] - sum(live.values())) / 2**30,
        after_step_min_free_mib=min(s["free_after"] for s in f["steps"]) / MiB,
        retries=f["retries"],
        host_rss_gib=gpu["rss_kib"] / MiB,
        elapsed_s=gpu["elapsed_s"],
        groups={
            k: dict(
                tensors=len(g["changed"]), scalars=g["scalars"], changed=sum(g["changed"].values())
            )
            for k, g in groups.items()
        },
    )


if __name__ == "__main__":
    print(json.dumps(report(*(json.loads(Path(p).read_text()) for p in sys.argv[1:])), indent=2))
