import json, sys, time, subprocess
from pathlib import Path

root = Path.cwd().parents[1]
sys.path.insert(0, str(root))
from bitdraft.runtime.server import (
    launch_server,
    request,
    port_number,
    completion_payload,
    native_counts,
)

binary = root / "artifacts/qwen4/runtime/build/bin/llama-server"
model = next(Path.cwd().glob("*IQ3_XXS.gguf"))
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
ctx = 16384 if "16k" in sys.argv[1] else 4096
if ctx == 16384:
    cases = {
        "long": cases["long"].replace(
            "event 0 ",
            "".join(
                f"event {i} queue {i % 4} delay {i * 11 % 97}ms status ok\n"
                for i in range(130, 925)
            )
            + "event 0 ",
        )
    }
for depth in map(int, sys.argv[2:]):
    out = Path(sys.argv[1]) / str(depth)
    out.mkdir(exist_ok=False, parents=True)
    port = port_number()
    opts = [
        str(binary),
        "-m",
        str(model),
        "-ngl",
        "99",
        "--fit",
        "off",
        "-c",
        str(ctx),
        "-b",
        "512",
        "-ub",
        "256",
        "-np",
        "1",
        "-fa",
        "on",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--cache-ram",
        "0",
        "--no-webui",
        "--no-warmup",
        "--jinja",
        "--spec-type",
        "draft-dflash" if depth else "none",
    ]
    if depth:
        opts += [
            "-md",
            str(next(Path.cwd().glob("dflash*.gguf"))),
            "-ngld",
            "99",
            "--spec-draft-n-max",
            str(depth),
        ]
    (out / "argv.json").write_text(json.dumps(opts))
    with launch_server(opts, binary.parent, out / "server.log", port):
        for key, msg in [
            ("warm", "Return a numbered list of programming languages."),
            *cases.items(),
        ]:
            prompt = request(
                port,
                "apply-template",
                dict(messages=[dict(role="user", content=msg)], reasoning_effort="low"),
            )["prompt"]
            ids = request(
                port, "tokenize", dict(content=prompt, parse_special=True, add_special=True)
            )["tokens"]
            if len(ids) > ctx - 160 and ctx == 16384:
                ids = ids[:150] + ids[-(ctx - 400) :]
            assert 0 < len(ids) <= ctx - 160
            payload = completion_payload(ids, 32 if key == "warm" else 160, 8101)
            start = time.monotonic()
            r = request(port, "completion", payload)
            wall = time.monotonic() - start
            (out / (key + ".json")).write_text(json.dumps(dict(ids=ids, wall=wall, response=r)))
            assert (
                r["tokens"]
                and not r["truncated"]
                and r["tokens_evaluated"] == len(ids)
                and r["generation_settings"]["temperature"] == 0
            )
            t = r["timings"]
            c = native_counts(r, bool(depth))
            print(
                depth,
                key,
                len(ids),
                len(r["tokens"]),
                round(wall, 4),
                round(t["predicted_per_second"], 2),
                c,
                flush=True,
            )
            if depth and not c["proposed"]:
                raise ValueError("No proposals")
    print("released", depth, flush=True)
print("GENERATION_COMPLETE")
