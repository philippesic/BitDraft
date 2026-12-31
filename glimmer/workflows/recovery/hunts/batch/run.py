from pathlib import Path
import time, threading, subprocess, sys, json, re, statistics, os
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
pilot = root / "artifacts/glimmer-pilot"
cases = dict(
    code="Write a Python generator that merges several sorted iterators lazily using a heap. Include tests for duplicate values and empty iterators.",
    prose="Explain how to choose between a train and a rental car for a week in Norway. Include a concrete example and caveats.",
    math="Find the number of positive integer pairs x,y with x squared plus 3 times y squared equal to 196. Show your steps.",
    code2="In Rust, implement a bounded queue using a circular buffer and include a small unit test. Explain the ownership choices.",
    long="Review the following audit log. Describe how the faults cluster and propose a recovery plan. Quote relevant entries.\n"
    + "".join(
        f"event {i} queue {i % 4} delay {i * 11 % 97}ms status {'failure' if i % 13 == 0 else 'ok'}\n"
        for i in range(130)
    ),
)
msgs = list(cases.values())[:4] + [
    "Explain the difference between a process and a thread.",
    "Implement a linked list in C++ with RAII.",
    "How do I plan a vegetable garden in Seattle?",
    "Prove that there are infinitely many primes.",
]
if sys.argv[1] == "sched":
    msgs += [m + " Give a concise example." for m in msgs]
start = time.monotonic()
panel = sys.argv[1]


def bench(b, d, ctx=2048, extra=(), env=None):
    out = base / panel / f"{b}-{d}-{ctx}"
    out.mkdir(parents=True)
    port = port_number()
    cmd = json.loads((pilot / f"dc_b1_sk8/{d}/argv.json").read_text())[3:]
    for key, val in [("-np", b), ("-c", ctx * b), ("--port", port)]:
        cmd[cmd.index(key) + 1] = str(val)
    if panel.startswith(("iso", "width")):
        cmd[cmd.index("-b") + 1] = "2048"
        env = {"LD_PRELOAD": str(base / "nonunified.so"), **(env or {})}
        if not panel.startswith("width") and "off" not in panel:
            env["GLIMMER_ISOLATE"] = "1"
    if panel.startswith(("uni",)):
        cmd[cmd.index("-b") + 1] = "2048"
        cmd.extend(["-kvu", "-lv", "4"])
        env = {
            "LD_PRELOAD": str(base / "libllama.so.1"),
            "LLAMA_KV_ROWS_DISABLE": "1",
            "GGML_CUDA_DECODE_CONSISTENT_SPLIT_KV": "1",
        }
        if panel != "unioff":
            env["GLIMMER_ISOLATE"] = "1"
    if panel.startswith(("multi", "sched", "long")):
        cmd[cmd.index("-b") + 1] = "2048"
        env = {
            "LD_PRELOAD": str(base / "nonunified.so") + ":" + str(base / "libggml-cuda.so.1"),
            "GLIMMER_ISOLATE": "1",
        }
        if panel != "multioff":
            env["GLIMMER_MULTI"] = "1"
    if panel == "long":
        cmd[cmd.index("-b") + 1] = "8192"
    cmd.extend(extra)
    env = {"GGML_CUDA_DECODE_CONSISTENT_SPLIT_KV": "8", **(env or {})}
    (out / "cmd.json").write_text(json.dumps([cmd, env]))
    log = out / "server.log"
    print("START", b, d, ctx, flush=True)
    with launch_server(
        ["/usr/bin/env", *(k + "=" + v for k, v in env.items()), *cmd],
        Path(cmd[0]).parent,
        log,
        port,
        startup_timeout=50,
    ):

        def encode(m):
            prompt = request(
                port,
                "apply-template",
                dict(messages=[dict(role="user", content=m)], reasoning_effort="low"),
            )["prompt"]
            return request(
                port, "tokenize", dict(content=prompt, parse_special=True, add_special=True)
            )["tokens"]

        ids = [encode(m if ctx == 2048 else cases["long"] + "\n" + m) for m in msgs]
        if panel == "long":
            assert min(map(len, ids)) > 1536
            ids = [x[:1280] + x[-256:] for x in ids]

        def run(i, n, gate):
            p = completion_payload(ids[i], n, 8101)
            p.update(ignore_eos=True)
            if gate:
                gate.wait(timeout=10)
            t = time.monotonic()
            r = request(port, "completion", p, timeout=65)
            end = time.monotonic()
            assert (
                len(r["tokens"]) == n
                and not r["truncated"]
                and r["tokens_evaluated"] == len(ids[i])
                and r["generation_settings"]["temperature"] == 0
            )
            c = native_counts(r, bool(d))
            assert bool(c["proposed"]) == bool(d)
            return dict(
                i=i,
                n=n,
                slot=r["id_slot"],
                tokens=r["tokens"],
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

            wave([(i, 24) for i in range(b)])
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


def workloads(b):
    if panel == "sched":
        work = [(i, 32 if i % 2 == 0 else 160) for i in range(16)]
        for name in ["mixed", "sorted", "fill", "fill2", "sorted2", "mixed2"][: 1 if b == 1 else 6]:
            yield name, sorted(work, key=lambda x: x[1]) if name.startswith("sorted") else work
    else:
        yield "main", [(i, 128) for i in range(8)]


if panel.startswith("grid"):
    for b in [1, 2, 4, 8]:
        for d in [0, 3, 7]:
            bench(b, d)
elif panel == "sched":
    for b in [1, 8, 4, 2]:
        bench(b, 0)
elif panel == "iso2":
    for label in ["isooff", "isoon"]:
        panel = label
        for b in [2, 4, 8]:
            bench(b, 0)
elif panel == "long":
    for b in [1, 4]:
        for d in [0, 3]:
            bench(b, d, 4096)
elif panel == "uni":
    for label in ["unioff", "union"]:
        panel = label
        for b in [1, 2, 4, 8]:
            bench(b, 0)
elif panel == "multi":
    for label in ["multioff", "multion"]:
        panel = label
        for b in [2, 4, 8]:
            bench(b, 0)
elif panel == "validate":
    panel = "multid"
    for b in [2, 4, 8]:
        bench(b, 3)
    panel = "long"
    for b in [1, 4]:
        for d in [0, 3]:
            bench(b, d, 4096)
elif panel == "multid":
    for b in [2, 4, 8]:
        bench(b, 3)
elif panel == "unid":
    for b in [1, 4, 8]:
        bench(b, 3)
elif panel == "isod":
    for b in [2, 4, 8]:
        bench(b, 3)
print("BATCH_DONE", round(time.monotonic() - start, 2))
