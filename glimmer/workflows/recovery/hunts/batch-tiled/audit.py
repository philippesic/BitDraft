import json, re, sys, statistics
from pathlib import Path

base = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text())


def arm(panel, b, d, tile=4, ctx=2048, multi=1):
    return base / panel / f"{b}-{d}-{tile}-{ctx}-{multi}"


def ref_for(ctx, d, name):
    for parent in ["screen", "long", "near", "repeat", "confirm", "witness"]:
        path = arm(parent, 1, d, 4, ctx) / f"{name}.json"
        if path.exists():
            return read(path)["rows"]
    return None


print(
    "panel B d tile ctx multi pass n wall_s tok/s mean_s MiB B1ids B1textstop B1counts prop acc warm width/tile"
)
records = []
for folder in sys.argv[1:]:
    for p in sorted((base / folder).iterdir()):
        if not (p / "release.json").is_file() or not (p / "main.json").is_file():
            continue
        b, d, tile, ctx, multi = map(int, p.name.split("-"))
        assert b * (d + 1) <= 32
        cmd, env = read(p / "cmd.json")
        assert ("GLIMMER_MULTI" in env) == bool(multi)
        assert int(env["GGML_CUDA_DC_TILE"]) == tile
        assert read(p / "release.json") == dict(reaped=True, returncode=0)
        for lib in env["LD_PRELOAD"].split(":"):
            assert lib in (p / "library-maps.txt").read_text()
        raw = (p / "server.log").read_text()
        assert (
            "bitdraft_dc_summary limit=32 split_kv_cap=8" in raw and "GLIMMER_ISOLATE rows=" in raw
        )
        assert (f"n_max={d}, n_min=0, p_min=0.00" in raw) == bool(d)
        assert f"n_slots = {b}, n_ctx_slot = {ctx}, kv_unified = 'false'" in raw
        assert bool(d) == ("adding speculative implementation 'draft-dflash2'" in raw)
        assert "bitdraft_dc limit=32 split_kv_cap=8 moe=0 fusion=off" in raw
        for op in ["vec", "split"]:
            assert (f"GLIMMER_MULTI {op} nseq=" in raw) == bool(b > 1 and multi)
        dispatch = sorted(
            set(tuple(map(int, x)) for x in re.findall(r"dc_tile width=(\d+) tile=(\d+)", raw))
        )
        assert dispatch and all(2 <= w <= 32 and w % t == 0 and t <= tile for w, t in dispatch)
        if b * (d + 1) > 1 and tile == 4:
            assert max(t for w, t in dispatch) > 1
        ids = read(p / "ids.json")
        assert ids == read(arm("screen" if ctx == 2048 else "long", 1, 0, 4, ctx) / "ids.json")
        warm = read(p / "warm.json")
        warmok = sum(r["tokens"] == ref_for(ctx, 0, "main")[r["i"]]["tokens"][:24] for r in warm)
        if multi:
            assert warmok == b
        mem = max(map(int, (p / "mem.txt").read_text().split()))
        for name in ["main", "tails"]:
            if not (p / f"{name}.json").exists():
                continue
            run = read(p / f"{name}.json")
            rows = run["rows"]
            target = ref_for(ctx, 0, name)
            counts = ref_for(ctx, d, name)
            matches = sum(r["tokens"] == t["tokens"] for r, t in zip(rows, target, strict=True))
            texts = sum(
                (r["text"], r["stop"]) == (t["text"], t["stop"])
                for r, t in zip(rows, target, strict=True)
            )
            countok = (
                sum(r["counts"] == t["counts"] for r, t in zip(rows, counts, strict=True))
                if counts
                else None
            )
            if multi and (matches, texts, countok) != (8, 8, 8):
                print("CHECK", p, name, matches, texts, countok)
            for i, r in enumerate(rows):
                s = r["settings"]
                assert (
                    r["i"] == i
                    and r["stop"] == "limit"
                    and len(r["tokens"]) == r["n"] == s["n_predict"]
                )
                assert (
                    s["seed"],
                    s["temperature"],
                    s["ignore_eos"],
                    s["top_k"],
                    s["top_p"],
                    s["min_p"],
                ) == (8101, 0, True, 0, 1, 0)
                assert r["timings"]["cache_n"] == 0 and r["timings"]["prompt_n"] == len(ids[i])
                assert bool(d) == bool(r["counts"]["proposed"])
            proposed, accepted = [
                sum(r["counts"][k] for r in rows) for k in ("proposed", "accepted")
            ]
            n = sum(len(r["tokens"]) for r in rows)
            wall = run["wall"]
            assert wall >= max(r["end"] for r in rows) - min(r["t"] for r in rows)
            print(
                folder,
                b,
                d,
                tile,
                ctx,
                multi,
                name,
                n,
                f"{wall:.5f}",
                f"{n / wall:.2f}",
                f"{statistics.mean(r['wall'] for r in rows):.3f}",
                mem,
                matches,
                texts,
                countok,
                proposed,
                accepted,
                f"{warmok}/{b}",
                ",".join(f"{w}/{t}" for w, t in dispatch),
            )
            records.append((b, d, tile, ctx, multi, name, n, wall, mem, matches, texts, countok))
print("Pooled full matches only. B d tile ctx passes seconds rate peak")
for key in sorted(set(r[:4] for r in records)):
    runs = [r for r in records if r[:4] == key and r[4:6] == (1, "main") and r[-3:] == (8, 8, 8)]
    if not runs:
        continue
    n = sum(r[6] for r in runs)
    w = sum(r[7] for r in runs)
    print(*key, len(runs), f"{w:.4f} {n / w:.3f}", max(r[8] for r in runs))
