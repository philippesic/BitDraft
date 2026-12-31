import json, re, sys
from pathlib import Path
from collections import defaultdict
from statistics import mean

base = Path(__file__).resolve().parent
libs = base.parent / "batch-tiled"
pilot = base.parents[2] / "glimmer-pilot"
read = lambda p: json.loads(p.read_text())
data = defaultdict(list)
ntimed = nwarm = nservers = 0
for panel in sys.argv[1:]:
    eos = panel.startswith("eos")
    short = panel in ("screen", "repeat")
    ctx = 2048 if eos or short else 4096
    kind = "eos" if eos else ("short" if short else "long")
    folder = (libs if short else base) / panel
    ref = folder.parent / ("screen" if short else kind) / f"1-0-4-{ctx}-1"
    primary = "waves" if eos else "main"
    reference = read(ref / f"{primary}.json")["rows"]
    assert [r["i"] for r in reference] == list(range(8))
    ids = read(ref / "ids.json")
    print(
        panel,
        "prompt",
        list(map(len, ids)),
        sum(map(len, ids)),
        "generated",
        [r["n"] for r in reference],
        sum(r["n"] for r in reference),
        "EOS",
        sum(r["stop"] == "eos" for r in reference),
    )
    if not eos:
        prior = base.parent / "batch" / ("grid2/1-0-2048" if short else "long/1-0-4096")
        assert [r["tokens"] for r in reference] == [
            r["tokens"] for r in read(prior / "main.json")["rows"]
        ]
    expected_arms = {
        "long": {(1, 0), (1, 1), (1, 3), (2, 0), (2, 1), (2, 3), (4, 0), (4, 3)},
        "reverse": {(2, 0), (2, 1), (2, 3)},
        "eos2": {(2, 0), (2, 3), (4, 0), (4, 3)},
    }.get(panel, {(b, d) for b in (1, 2, 4) for d in (0, 3)})
    checked = set()
    for p in sorted(folder.glob("*-*-4-*-1")):
        if not (p / "release.json").is_file():
            print("INCOMPLETE", p)
            continue
        b, d, tile, nctx, multi = map(int, p.name.split("-"))
        if short and b > 4:
            continue
        assert nctx == ctx and b * (d + 1) <= 32 and (tile, multi) == (4, 1)
        cmd, env = read(p / "cmd.json")
        expected = read(pilot / f"dc_b1_sk8/{3 if d else 0}/argv.json")[3:]
        for k, v in [
            ("-np", b),
            ("-b", 2048 if ctx == 2048 else 8192),
            ("-c", ctx * b),
            ("--port", cmd[cmd.index("--port") + 1]),
        ] + ([("--spec-draft-n-max", d)] if d else []):
            expected[expected.index(k) + 1] = str(v)
        assert expected == cmd and cmd[cmd.index("--cache-ram") + 1] == "0"
        assert env == dict(
            GGML_CUDA_DECODE_CONSISTENT="32",
            GGML_CUDA_DECODE_CONSISTENT_SPLIT_KV="8",
            GGML_CUDA_DC_TILE="4",
            GLIMMER_MULTI="1",
            GLIMMER_ISOLATE="1",
            LD_PRELOAD=f"{libs}/nonunified.so:{libs}/libggml-cuda.so.1",
        )
        assert read(p / "release.json") == dict(reaped=True, returncode=0)
        maps = (p / "library-maps.txt").read_text()
        assert all(lib in maps for lib in env["LD_PRELOAD"].split(":"))
        log = (p / "server.log").read_text()
        assert (
            "bitdraft_dc limit=32 split_kv_cap=8 moe=0 fusion=off" in log
            and "GLIMMER_ISOLATE rows=" in log
        )
        assert "bitdraft_dc_summary limit=32 split_kv_cap=8" in log
        assert (f"n_max={d}, n_min=0, p_min=0.00" in log) == bool(d)
        assert ("adding speculative implementation 'draft-dflash2'" in log) == bool(d)
        assert f"n_slots = {b}, n_ctx_slot = {ctx}, kv_unified = 'false'" in log
        for op in ["vec", "split"]:
            assert (f"GLIMMER_MULTI {op} nseq=" in log) == (b > 1)
        dispatch = sorted(
            set(tuple(map(int, x)) for x in re.findall(r"dc_tile width=(\d+) tile=(\d+)", log))
        )
        assert all(2 <= w <= 32 and w % t == 0 and 1 <= t <= 4 for w, t in dispatch)
        width = b * (d + 1)
        if width > 1:
            assert (width, min(4, width)) in dispatch, (p, dispatch)
        mem = max(map(int, (p / "mem.txt").read_text().split()))
        print("checked", p.name, mem, "MiB", "tiles", ",".join(f"{w}/{t}" for w, t in dispatch))
        assert ids == read(p / "ids.json")
        counts = read(ref.with_name(f"1-{d}-4-{ctx}-1") / f"{primary}.json")["rows"]
        warm = read(p / "warm.json")
        assert len(warm) == b
        checked.add((b, d))
        nservers += 1
        nwarm += b
        panels = (
            ["warm", primary]
            + (["fill"] if eos and b > 1 else [])
            + (["group"] if eos and b == 2 else [])
            + (["fill32"] if panel == "eos2" else [])
        )
        for name in panels:
            iswarm = name == "warm"
            run = read(p / f"{name}.json")
            rows = warm if iswarm else run["rows"]
            order = list(range(b if iswarm else 8))
            if name == "fill32":
                order *= 4
            if name == "group":
                order.sort(key=lambda i: reference[i]["n"])
            assert [r["i"] for r in rows] == order
            for r in rows:
                i = r["i"]
                s = r["settings"]
                ts = r["timings"]
                assert (
                    s["seed"],
                    s["temperature"],
                    s["top_k"],
                    s["top_p"],
                    s["min_p"],
                    s["ignore_eos"],
                    s["n_predict"],
                ) == (8101, 0, 0, 1, 0, not eos, 24 if iswarm else (256 if eos else 128))
                assert (
                    s["grammar"] == ""
                    and s["stop"] == []
                    and ("draft-dflash" in s["speculative.types"]) == bool(d)
                )
                assert r["prompt"] == len(ids[i]) == ts["prompt_n"] and ts["cache_n"] == 0
                assert len(r["tokens"]) == r["n"] == ts["predicted_n"] <= s["n_predict"]
                assert (
                    r["stop"] == "limit"
                    and r["n"] == s["n_predict"]
                    or eos
                    and r["stop"] == "eos"
                    and r["tokens"][-1] in (200001, 200008)
                )
                c = r["counts"]
                assert (
                    0
                    <= c["accepted"]
                    == ts.get("draft_n_accepted", 0)
                    <= c["proposed"]
                    == ts.get("draft_n", 0)
                )
                assert bool(c["proposed"]) == bool(d)
                if iswarm:
                    assert r["tokens"] == reference[i]["tokens"][:24]
                else:
                    assert all(r[k] == reference[i][k] for k in ("tokens", "text", "stop")), (
                        p,
                        name,
                        i,
                    )
                    assert c == counts[i]["counts"], (p, name, i)
            if not name.startswith("fill"):
                for j in range(0, len(rows), b):
                    group = rows[j : j + b]
                    assert len({r["slot"] for r in group}) == b and max(
                        r["t"] for r in group
                    ) < min(r["end"] for r in group)
                    if j:
                        assert max(r["end"] for r in rows[:j]) <= min(r["t"] for r in group)
            else:
                assert max(r["t"] for r in rows[:b]) < min(r["end"] for r in rows[:b]) and rows[b][
                    "t"
                ] < max(r["end"] for r in rows[:b])
            if iswarm:
                continue
            ntimed += len(rows)
            wall = run["wall"]
            n = sum(r["n"] for r in rows)
            assert wall >= max(r["end"] for r in rows) - min(r["t"] for r in rows)
            assert abs(n / wall - run["tps"]) < 1e-8
            data[kind, name, b, d].append((wall, n, mem, rows))
            print(f"  {panel} {b} d{d} {name} {n} {wall:.5f}s {n / wall:.2f} tok/s")
    assert checked == expected_arms, (panel, checked, expected_arms)
print("servers", nservers, "warm", nwarm, "timed", ntimed)
print(
    "workload mode B d passes tokens wall_s tok/s change% mean_prefill_ms mean_decode_ms mean_http_ms occupancy% peakMiB accepted proposed"
)
for (kind, name, b, d), runs in sorted(data.items()):
    rows = sum([x[3] for x in runs], [])
    W = sum(x[0] for x in runs)
    N = sum(x[1] for x in runs)
    ctl = data.get((kind, name, b, 0), [])
    delta = (
        100 * (N * sum(x[0] for x in ctl) / W / sum(x[1] for x in ctl) - 1) if ctl else float("nan")
    )
    print(
        kind,
        name,
        b,
        d,
        len(runs),
        N,
        f"{W:.4f} {N / W:.2f} {delta:+.2f}",
        *(round(mean(r["timings"][k + "_ms"] for r in rows), 1) for k in ("prompt", "predicted")),
        round(1000 * mean(r["wall"] for r in rows), 1),
        round(100 * sum(r["wall"] for r in rows) / b / W, 1),
        max(x[2] for x in runs),
        *(sum(r["counts"][k] for r in rows) for k in ("accepted", "proposed")),
    )
    if b == 2 and not name.startswith("fill"):
        for wall, n, mem, rs in runs:
            waves = [rs[j : j + b] for j in range(0, len(rs), b)]
            print(
                "  wave_ms",
                *[
                    round(1000 * (max(r["end"] for r in group) - min(r["t"] for r in group)))
                    for group in waves
                ],
            )
