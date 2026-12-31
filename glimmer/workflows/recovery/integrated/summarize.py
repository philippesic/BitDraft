import sys
from pathlib import Path

from bench import ARMS, KEYS, read, run


def summarize(root):
    run(root, ARMS, True)
    rows = read(root / "results.json")
    for name, row in rows.items():
        assert len(row["server_mib"]) == 2
        print(name, row["dc"], row["tiles"], row["w1"])
    print("Pooled launch pairs")
    for names in (
        ("target", "target-opt"),
        ("q4", "q4-opt"),
        ("scalar",),
        ("w1", "w1-repeat"),
        ("w1-opt", "w1-opt-repeat"),
        ("w1-narrow",),
    ):
        data = [rows[name] for name in names]
        tokens, wall, proposed, accepted = [
            sum(r[k] for r in data) for k in ("tokens", "wall", "proposed", "accepted")
        ]
        tps = tokens / wall
        if names[0] == "target":
            target = tps
        print(
            names,
            tokens,
            f"{wall:.6f}s {tps:.3f} t/s {tps / target:.4f}x",
            accepted,
            proposed,
            f"{accepted / max(1, proposed):.4%}",
        )
    for name in ("target", "q4", "w1"):
        print(name)
        for key in KEYS[1:]:
            raw = read(root / name / f"{key}.json")
            t = raw["response"]["timings"]
            print(
                key,
                len(raw["ids"]),
                t.get("draft_n", 0),
                t.get("draft_n_accepted", 0),
                f"{raw['wall']:.4f}",
            )
    for name in ARMS:
        for key in KEYS:
            row = read(root / name / f"{key}.json")
            ref = read(root / "target" / f"{key}.json")
            assert row["ids"] == ref["ids"]
            for field in ("tokens", "content", "stop_type", "stop", "stopping_word"):
                assert ref["response"][field] == row["response"][field]
    print("Fresh target exact", len(ARMS) * len(KEYS))


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
