from pathlib import Path
import time, threading, subprocess, sys, json, re, os
from concurrent.futures import ThreadPoolExecutor

root = Path.cwd()
sys.path.insert(0, str(root))
from bitdraft.runtime.server import (
    launch_server,
    request,
    port_number,
    completion_payload,
    native_counts,
)

base = Path(__file__).resolve().parent
libs = base.parent / "batch-tiled"
pilot = root / "artifacts/glimmer-pilot"
msgs = [
    "What is the capital of Finland? Reply with the city name alone.",
    "Explain in three short sentences why trail markers help hikers in fog.",
    "Translate 'good night' into Spanish. Reply with only the translation.",
    "Give a Python function to calculate the mean of a nonempty list and one example call. Only code.",
    "Output the next letter in the sequence A B C D. One letter only.",
    "Write a friendly two-sentence invitation to a neighborhood seed exchange next Sunday.",
    "Classify this item's color as red, blue or green. The item is a ripe strawberry. Return just the label.",
    "List three ways to keep bread fresh. Explain each in a few words.",
]
import quota

start = time.monotonic()
panel = sys.argv[1]


def guard(min_mib):
    available = int(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
        )
    )
    print("GPU free MiB", available, flush=True)
    assert available >= min_mib, "insufficient VRAM"


def bench(b, d, tile=4, ctx=2048, multi=True):
    guard(15100)
    assert b <= 4
    assert b * (d + 1) <= 32
    out = base / panel / f"{b}-{d}-{tile}-{ctx}-{int(multi)}"
    out.mkdir(parents=True)
    port = port_number()
    cmd = json.loads((pilot / f"dc_b1_sk8/{3 if d else 0}/argv.json").read_text())[3:]
    if d:
        cmd[cmd.index("--spec-draft-n-max") + 1] = str(d)
    for key, val in [
        ("-np", b),
        ("-c", ctx * b),
        ("--port", port),
        ("-b", 2048),
    ]:
        cmd[cmd.index(key) + 1] = str(val)
    env = {
        "GGML_CUDA_DECODE_CONSISTENT": "32",
        "GGML_CUDA_DECODE_CONSISTENT_SPLIT_KV": "8",
        "GGML_CUDA_DC_TILE": str(tile),
        "LD_PRELOAD": str(libs / "nonunified.so") + ":" + str(libs / "libggml-cuda.so.1"),
        "GLIMMER_ISOLATE": "1",
    }
    if multi:
        env["GLIMMER_MULTI"] = "1"
    assert "GLIMMER_MULTI" not in os.environ
    quota.check()
    (out / "cmd.json").write_text(json.dumps([cmd, env]))
    log = out / "server.log"
    print("START", b, d, ctx, tile, multi, flush=True)
    with launch_server(
        ["/usr/bin/env", *(k + "=" + v for k, v in env.items()), *cmd],
        Path(cmd[0]).parent,
        log,
        port,
        startup_timeout=50,
    ):
        guard(1000)

        def encode(m):
            prompt = request(
                port,
                "apply-template",
                dict(messages=[dict(role="user", content=m)], reasoning_effort="low"),
            )["prompt"]
            return request(
                port, "tokenize", dict(content=prompt, parse_special=True, add_special=True)
            )["tokens"]

        ids = [encode(m) for m in msgs]
        assert all(0 < len(x) < ctx - 256 for x in ids)
        (out / "ids.json").write_text(json.dumps(ids))
        (out / "messages.json").write_text(json.dumps(msgs))

        def run(i, n, gate):
            p = completion_payload(ids[i], n, 8101)
            p.update(ignore_eos=False)
            if gate:
                gate.wait(timeout=10)
            t = time.monotonic()
            r = request(port, "completion", p, timeout=65)
            end = time.monotonic()
            assert (
                0 < len(r["tokens"]) <= n
                and len(r["tokens"]) == r["tokens_predicted"]
                and r["stop_type"] in ("limit", "eos")
                and not r["truncated"]
                and r["tokens_evaluated"] == len(ids[i])
                and r["generation_settings"]["temperature"] == 0
            )
            c = native_counts(r, bool(d))
            assert bool(c["proposed"]) == bool(d)
            return dict(
                i=i,
                n=len(r["tokens"]),
                slot=r["id_slot"],
                tokens=r["tokens"],
                text=r["content"],
                stop=r["stop_type"],
                settings=r["generation_settings"],
                prompt=len(ids[i]),
                t=t,
                end=end,
                wall=end - t,
                counts=c,
                timings=r["timings"],
            )

        with ThreadPoolExecutor(b) as pool:

            def wave(group):
                gate = threading.Barrier(len(group))
                rows = list(pool.map(lambda x: run(*x, gate), group))
                assert len(set(x["slot"] for x in rows)) == len(group)
                return rows

            warm = wave([(i, 24) for i in range(b)])
            (out / "warm.json").write_text(json.dumps(warm))
            guard(900)
            sampler = subprocess.Popen(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                    "-lms",
                    "200",
                ],
                stdout=subprocess.PIPE,
                text=True,
            )
            try:
                for name, work in workloads(b):
                    previous = re.findall(r"graphs reused =\s*(\d+)", log.read_text())
                    t = time.monotonic()
                    if name.startswith("fill"):
                        rows = list(pool.map(lambda x: run(*x, None), work))
                    else:
                        rows = sum([wave(work[i : i + b]) for i in range(0, len(work), b)], [])
                    wall = time.monotonic() - t
                    reuse = re.findall(r"graphs reused =\s*(\d+)", log.read_text())
                    result = dict(
                        rows=rows,
                        wall=wall,
                        tps=sum(r["n"] for r in rows) / wall,
                        occupancy=sum(r["wall"] for r in rows) / wall / b,
                        reuse=int(reuse[-1]) - int(previous[-1]) if previous and reuse else None,
                    )
                    (out / f"{name}.json").write_text(json.dumps(result))
                    check_panel(rows, ids, warm, d)
                    print(
                        "RESULT",
                        b,
                        d,
                        name,
                        round(result["tps"], 2),
                        round(result["occupancy"], 3),
                        result["reuse"],
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
            finally:
                sampler.terminate()
                (out / "mem.txt").write_text(sampler.communicate()[0])
    guard(15100)
    if "LD_PRELOAD" in env:
        assert all(
            lib in (out / "library-maps.txt").read_text() for lib in env["LD_PRELOAD"].split(":")
        )
        for op in ["vec", "split"]:
            assert (f"GLIMMER_MULTI {op} nseq=" in log.read_text()) == (
                "GLIMMER_MULTI" in env and b > 1
            )
        assert ("GLIMMER_ISOLATE rows=" in log.read_text()) == ("GLIMMER_ISOLATE" in env)
    assert "bitdraft_dc limit=32" in log.read_text()

    raw = log.read_text()
    assert "kv_unified = 'false'" in raw and "split_kv_cap=8" in raw
    tiles = re.findall(r"dc_tile width=(\d+) tile=(\d+)", raw)
    if b > 1 or d:
        assert tiles and (max(int(t) for w, t in tiles) == 1) == (tile == 1)


def check_panel(rows, ids, warm, d):
    reference = base / "eos" / "1-0-4-2048-1"
    assert ids == json.loads((reference / "ids.json").read_text())
    target = json.loads((reference / "waves.json").read_text())["rows"]
    counts = json.loads((reference.with_name(f"1-{d}-4-2048-1") / "waves.json").read_text())["rows"]
    assert len(rows) in (8, 32)
    assert sorted(r["i"] for r in rows) == sorted(list(range(8)) * (len(rows) // 8))
    for r in rows:
        i = r["i"]
        for k in ["tokens", "text", "stop"]:
            assert r[k] == target[i][k], (panel, d, i, k)
        assert r["counts"] == counts[i]["counts"], (panel, d, i, "counts")
        assert r["timings"]["cache_n"] == 0 and r["timings"]["prompt_n"] == r["prompt"]
    assert all(r["tokens"] == target[r["i"]]["tokens"][:24] for r in warm)


def workloads(b):
    work = [(i, 256) for i in range(8)]
    if b == 1:
        yield "waves", work
        return
    target = json.loads((base / "eos/1-0-4-2048-1/waves.json").read_text())["rows"]
    runs = [("waves", work), ("fill", work)]
    if b == 2:
        runs.append(("group", sorted(work, key=lambda x: target[x[0]]["n"])))
    yield from runs if panel == "eos" else reversed(runs)
    if panel == "eos2":
        yield "fill32", work * 4


plans = {
    "eos": [(1, 0), (1, 3), (2, 3), (2, 0), (4, 0), (4, 3)],
    "eos2": [(2, 0), (2, 3), (4, 3), (4, 0)],
}
for b, d in plans[panel]:
    bench(b, d)
print("BATCH_DONE", round(time.monotonic() - start, 2))
