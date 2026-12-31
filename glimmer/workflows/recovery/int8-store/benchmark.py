from __future__ import annotations

import json
import os
import resource
import statistics
import tempfile
from pathlib import Path
from time import perf_counter

import torch
from archive import HERE, PACKED, SOURCES, WIDTH, Archive, PackedCorpus, build
from train_input import Policy, TrainingCorpus

POLICY = Policy(min_labels=1, group_windows=2048)


def scan(corpora):
    start = perf_counter()
    positions = windows = labels = groups = 0
    for corpus in corpora:
        for cursor in range(len(corpus)):
            cap, batch, _ = corpus.sample(cursor)
            positions += batch[-1].anchor
            labels += sum(len(w.labels) for w in batch)
            windows += len(batch)
            groups += 1
            del cap, batch
    return perf_counter() - start, (positions, groups, windows, labels)


def main():
    print(
        json.dumps(
            dict(affinity=sorted(os.sched_getaffinity(0)), torch_threads=torch.get_num_threads())
        )
    )
    archives = [Archive(name) for name in SOURCES]
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        start = perf_counter()
        for name in SOURCES:
            build(name, base=Path(tmp))
        elapsed = perf_counter() - start
    totals = {}
    for archive in archives:
        files = [p for p in archive.root.rglob("*") if p.is_file()]
        positions = sum(r.length for r in archive.rows)
        sizes = dict(
            rows=len(archive.rows),
            positions=positions,
            bf16=positions * WIDTH * 2,
            capture=sum(r.size for r in archive.rows),
            packed=sum(p.stat().st_size for p in files if p.name == PACKED),
            archive=sum(p.stat().st_size for p in files),
        )
        print(json.dumps(dict(name=archive.root.name, **sizes)))
        for k, v in sizes.items():
            totals[k] = totals.get(k, 0) + v
    print(
        json.dumps(
            dict(
                **totals,
                build_seconds=elapsed,
                build_positions_s=totals["positions"] / elapsed,
                build_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        )
    )
    paths = dict(
        roundtrip=[TrainingCorpus(a.source, POLICY) for a in archives],
        packed=[PackedCorpus(a, POLICY) for a in archives],
    )
    timings = {name: [] for name in paths}
    expected = (11246, 9, 2691, 39462)
    for i in range(4):
        for name in list(paths)[:: 1 if i % 2 == 0 else -1]:
            elapsed, counts = scan(paths[name])
            if counts != expected:
                raise ValueError(counts)
            if i:
                timings[name].append(elapsed)
    for name, times in timings.items():
        median = statistics.median(times)
        print(
            json.dumps(
                dict(
                    path=name,
                    decoded_positions=expected[0],
                    groups=expected[1],
                    windows=expected[2],
                    labels=expected[3],
                    seconds=times,
                    median_seconds=median,
                    decoded_positions_s=expected[0] / median,
                )
            )
        )
    print(
        json.dumps(
            dict(
                speedup=statistics.median(timings["roundtrip"])
                / statistics.median(timings["packed"]),
                total_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        )
    )


if __name__ == "__main__":
    main()
