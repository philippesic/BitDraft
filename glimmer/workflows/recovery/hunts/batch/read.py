from pathlib import Path
import json, sys, statistics

base = Path(__file__).resolve().parent


def rows(f):
    return json.loads(f.read_text())["rows"]


def parity(rs, f):
    if not f.exists():
        return "-"
    ref = {r["i"]: r["tokens"] for r in rows(f)}
    return sum(r["tokens"] == ref[r["i"]][: r["n"]] for r in rs)


for p in sys.argv[1:]:
    print(
        p,
        "B d ctx mode tok/s busy% MiB match_same match_B1 match_ctrl reuse proposed accepted mean_wall",
    )
    for directory in sorted((base / p).glob("*-*")):
        b, d, c = directory.name.split("-")
        for f in sorted(directory.glob("*.json")):
            if f.stem in ["server-owner", "cmd"]:
                continue
            data = json.loads(f.read_text())
            if "rows" not in data:
                continue
            rs = data["rows"]
            mem = directory / "mem.txt"
            grid = base / ("long" if c != "2048" else "grid2")
            same = grid / f"{b}-0-{c}" / "main.json"
            single = grid / f"1-0-{c}" / "main.json"
            ctrl = grid / directory.name / "main.json"
            if p.startswith("multi"):
                same = base / "multion" / f"{b}-0-2048" / "main.json"
                ctrl = base / "multioff" / f"{b}-0-2048" / "main.json"
            if p.startswith("uni"):
                single = base / "union" / "1-0-2048" / "main.json"
                same = base / "union" / f"{b}-0-2048" / "main.json"
                ctrl = base / "unioff" / f"{b}-0-2048" / "main.json"
            if p == "sched":
                same = base / p / f"{b}-0-{c}" / "mixed.json"
                single = base / p / "1-0-2048" / "mixed.json"
                ctrl = directory / "mixed.json"
            print(
                b,
                d,
                c,
                f.stem,
                round(data["tps"], 2),
                round(data["occupancy"] * 100, 1),
                max(map(int, mem.read_text().split())) if mem.exists() else "-",
                *(parity(rs, k) for k in (same, single, ctrl)),
                data["reuse"],
                *(sum(r["counts"][k] for r in rs) for k in ["proposed", "accepted"]),
                round(statistics.mean(r["wall"] for r in rs), 3),
            )
