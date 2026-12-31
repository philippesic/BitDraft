from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

from budget import MiB, budget, narrow, official, wide
from probe import ROOT, TIMED, TRACED, WARM, check_inputs


def trace_totals(trace):
    times = Counter()
    peaks = Counter()
    increments = Counter()
    prior = trace["stages"][0]["allocated"]
    for stage in trace["stages"][1:]:
        phase = stage["end"]
        times[phase] += stage["ms"]
        peaks[phase] = max(peaks[phase], stage["peak_allocated"] - prior)
        increments[phase] += stage["allocated"] - prior
        prior = stage["allocated"]
    return times, peaks, increments


def summarize(data, cfg):
    assert data["sources"] == check_inputs()
    assert json.loads(json.dumps(cfg.to_dict())) == data["geometry"]
    assert data["total"] >= data["free"] >= data["cap"] + 1024 * MiB
    assert len(data["cases"]) == 3
    expected = budget(cfg)
    base = data["cases"][0]
    report = []
    for c in data["cases"]:
        assert c["live"] == expected["persistent"]
        assert c["groups"] == expected["trainable"]
        assert c["labels"] == 240 and c["distinct"] == 30
        assert c["updates"] == WARM + TIMED + TRACED
        assert len(c["seconds"]) == TIMED and len(c["traces"]) == TRACED
        assert all(len(t["stages"]) == 4 + 4 * (4 if c["piece_limit"] else 1) for t in c["traces"])
        assert all(t["chunks"] == c["traces"][0]["chunks"] for t in c["traces"])
        assert c["timed"]["peak_reserved"] <= data["cap"]
        rate = c["labels"] * TIMED / sum(c["seconds"])
        assert rate == c["labels_per_s"]
        summaries = [trace_totals(t) for t in c["traces"]]
        times = {name: statistics.median(s[0][name] for s in summaries) for name in summaries[0][0]}
        peaks = {name: max(s[1][name] for s in summaries) for name in summaries[0][0]}
        retained = {name: max(s[2][name] for s in summaries) for name in summaries[0][0]}
        peak = max(
            m["peak_allocated"]
            for m in [
                data["init"],
                c["model_ready"],
                c["warmup"],
                c["timed"],
                *(stage for t in c["traces"] for stage in t["stages"]),
            ]
        )
        reserve = max(
            m["peak_reserved"]
            for m in [
                data["init"],
                c["model_ready"],
                c["warmup"],
                c["timed"],
                *(stage for t in c["traces"] for stage in t["stages"]),
            ]
        )
        report.append(
            dict(
                chunks=[r for r, _ in c["traces"][0]["chunks"]],
                pieces_per_update=c["pieces"] // c["updates"],
                rate=rate,
                mean_ms=1000 * statistics.mean(c["seconds"]),
                median_ms=c["median_ms"],
                min_ms=min(c["seconds"]) * 1000,
                max_ms=max(c["seconds"]) * 1000,
                labels=c["labels"],
                max_loss_delta=max(
                    abs(a - b) for a, b in zip(c["warm_losses"], base["warm_losses"], strict=True)
                ),
                timed_alloc_mib=c["timed"]["peak_allocated"] / MiB,
                timed_reserved_mib=c["timed"]["peak_reserved"] / MiB,
                total_peak_mib=peak / MiB,
                total_reserved_mib=reserve / MiB,
                free_after_mib=c["timed_free"] / MiB,
                phase_ms=times,
                phase_peak_over_entry_mib={k: v / MiB for k, v in peaks.items()},
                phase_net_mib={k: v / MiB for k, v in retained.items()},
                alloc_retries=c["retries"],
                moved=len(c["changed_samples"]),
                binary=c["binary"],
            )
        )
    return dict(
        total_mib=data["total"] / MiB,
        free_mib=data["free"] / MiB,
        elapsed=data["elapsed_s"],
        cases=report,
    )


def verify_activation(data):
    assert data["sources"] == check_inputs() | {
        "activation.py": sha256((ROOT / "activation.py").read_bytes()).hexdigest()
    }
    assert data["distinct_blocks"] == 1
    assert json.loads(json.dumps(official.to_dict())) == data["geometry"]
    assert [c["context"] for c in data["cases"]] == [256, 2048]
    summaries = []
    for c in data["cases"]:
        stages = c["stages"]
        assert [s["end"] for s in stages] == ["begin"] + ["block"] * 5 + ["hidden", "release"]
        assert c["counts"]["tf32_calls"] == c["counts"]["packs"] == 15
        assert c["counts"]["adam"] == c["counts"]["recomputed"] == 0
        assert c["retained_mib"] == (stages[-2]["allocated"] - stages[0]["allocated"]) / MiB
        assert max(s["peak_reserved"] for s in stages) <= data["cap"]
        summaries.append(
            dict(
                context=c["context"],
                retained_mib=c["retained_mib"],
                fwd_delta_mib=c["peak_delta_mib"],
                alloc_mib=max(s["peak_allocated"] for s in stages) / MiB,
                reserved_mib=max(s["peak_reserved"] for s in stages) / MiB,
                release_delta_mib=(stages[-1]["allocated"] - stages[0]["allocated"]) / MiB,
            )
        )
    return summaries


if __name__ == "__main__":
    paths = [Path(p).resolve() for p in sys.argv[1:]]
    assert len(paths) == 3 and all(p.parent == ROOT for p in paths)
    inputs = [json.loads(p.read_text()) for p in paths]
    output = dict(wide=summarize(inputs[0], wide), narrow=summarize(inputs[1], narrow))
    output["activation"] = verify_activation(inputs[2])
    assert budget(official)["total"] > inputs[0]["total"]
    print(json.dumps(output, indent=2))
