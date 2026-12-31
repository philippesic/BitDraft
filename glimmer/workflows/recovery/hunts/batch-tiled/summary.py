from pathlib import Path
import json, statistics

base = Path(__file__).resolve().parent
for panel in ("main", "tails"):
    print(panel, "B target d3 delta_pct wall0 wall3 mean0 mean3 peak0 peak3")
    for b in (1, 2, 4, 8):
        rates, walls, means, peaks = [], [], [], []
        for d in (0, 3):
            paths = [base / p / f"{b}-{d}-4-2048-1" for p in ("screen", "repeat")]
            runs = [json.loads((p / f"{panel}.json").read_text()) for p in paths]
            rows = [r for run in runs for r in run["rows"]]
            wall = sum(run["wall"] for run in runs)
            rates.append(sum(len(r["tokens"]) for r in rows) / wall)
            walls.append(wall)
            means.append(statistics.mean(r["wall"] for r in rows))
            peaks.append(max(int(v) for p in paths for v in (p / "mem.txt").read_text().split()))
        print(
            b,
            *[
                round(t, 3)
                for t in (*rates, 100 * (rates[1] / rates[0] - 1), *walls, *means, *peaks)
            ],
        )
