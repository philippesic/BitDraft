from pathlib import Path
import json, statistics

base = Path(__file__).resolve().parent / "sched"


def read(b, mode):
    return json.loads((base / f"{b}-0-2048" / f"{mode}.json").read_text())


ref = {r["i"]: r["tokens"] for r in read(1, "mixed")["rows"]}
for b in [2, 4, 8]:
    for mode in ["mixed", "sorted", "fill"]:
        files = [read(b, m) for m in (mode, mode + "2")]
        elapsed = sum(x["wall"] for x in files)
        rs = [r for x in files for r in x["rows"]]
        assert all(sorted(r["i"] for r in x["rows"]) == list(range(16)) for x in files)
        rates = [round(x["tps"], 2) for x in files]
        print(
            b,
            mode,
            rates,
            round(3072 / elapsed, 2),
            round(sum(r["wall"] for r in rs) / elapsed / b * 100, 1),
            sum(ref[r["i"]] == r["tokens"] for r in rs),
            round(statistics.mean(r["wall"] for r in rs), 2),
            round(
                statistics.mean(
                    r["end"] - min(s["t"] for s in x["rows"]) for x in files for r in x["rows"]
                ),
                2,
            ),
            sum(x["reuse"] for x in files),
            [
                sum(r["t"] < min(s["end"] for s in x["rows"] if s["n"] == 160) for r in x["rows"])
                for x in files
            ],
        )
