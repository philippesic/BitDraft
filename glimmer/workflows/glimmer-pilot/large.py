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
from concurrent.futures import ThreadPoolExecutor
import threading,hashlib,statistics
for b in map(int,sys.argv[2:]):
 for depth in [0]:
    ctx=b*2048
    out=Path(sys.argv[1])/f"{b}-{depth}"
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
        str(b),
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
        msgs=list(cases.values())[:4]+["Explain the difference between a process and a thread.","Implement a linked list in C++ with RAII.","How do I plan a vegetable garden in Seattle?","Prove that there are infinitely many primes."]
        def tokenize(msg):
            prompt=request(port,"apply-template",dict(messages=[dict(role="user",content=msg)],reasoning_effort="low"))["prompt"]
            return request(port,"tokenize",dict(content=prompt,parse_special=True,add_special=True))["tokens"]
        ids=[tokenize(f"Example {j}. "+m) for j in range(4) for m in msgs]
        def run(i):
            p=completion_payload(ids[i],128 if i>=0 else 16,8101)
            p.update(cache_prompt=False,ignore_eos=True)
            gate.wait()
            t=time.monotonic()
            r=request(port,"completion",p)
            w=time.monotonic()-t
            assert not r["truncated"] and len(r["tokens"])==p["n_predict"]
            c=native_counts(r,bool(depth))
            assert bool(c['proposed'])==bool(depth)
            return dict(i=i,wall=w,slot=r["id_slot"],timings=r["timings"],digest=hashlib.sha256(str(r["tokens"]).encode()).hexdigest())
        with ThreadPoolExecutor(b) as pool:
            gate=threading.Barrier(b)
            list(pool.map(run,[-1]*b))
            rows=[]
            wall=0
            for j in range(0,32,b):
                t=time.monotonic()
                group=list(pool.map(run,range(j,j+b)))
                wall+=time.monotonic()-t
                assert len(set(x["slot"] for x in group))==b
                rows+=group
            mem=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True).strip()
            (out/"result.json").write_text(json.dumps(dict(rows=rows,wall=wall,mem=mem)))
            print(b,depth,round(4096/wall,2),round(statistics.mean(x["wall"] for x in rows),3),mem,flush=True)
print("BATCH_COMPLETE")
