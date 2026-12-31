import ast
import datetime as dt
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

D = Path(__file__).resolve().parent
R = D.parent
I = R / "integrated"
sys.path.insert(0, str(I))
import bench as b

assert __debug__
RAW = R / "raw-head/v1"
BASE = I / "integrated-http2"
ARMS = {
    "target": ("target", None),
    "pilot": ("q4", None),
    "matched": ("q4", "matched-Q4_K"),
    "scaled": ("w1", None),
    "raw4": ("w1", "w1a8-Q4_K"),
    "raw6": ("w1", "w1a8-Q6_K"),
}
FIELDS = ("tokens", "content", "stop_type", "stopping_word", "stop")

def guard(slack):
    value = subprocess.check_output(["python3", str(R / "astra_remaining.py")], text=True, timeout=12)
    now = dt.datetime.now(ZoneInfo("America/Los_Angeles"))
    print(now.isoformat(), value.strip(), flush=True)
    assert ast.literal_eval(value)["primary"] >= 10, "HANDOFF"
    assert now + dt.timedelta(seconds=slack) < now.replace(hour=4, minute=15, second=0, microsecond=0)

def argv(arm, port):
    base, variant = ARMS[arm]
    args = b.argv(base, port)
    saved = b.read(BASE / base / "argv.json")
    saved[saved.index("--port")+1] = str(port)
    assert args == saved
    if variant:
        args[args.index("-md")+1] = str(RAW / (variant + ".gguf"))
    return args

def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)

def verify(row, key, arm, controls, targets):
    base = ARMS[arm][0]
    pair = b.verify_result(row, key, base, controls.setdefault(arm, {}))
    r = row["response"]
    signature = [r[k] for k in FIELDS]
    if key not in targets:
        assert arm == "target"
        targets[key] = signature
    assert signature == targets[key] and r["stop_type"] == "limit" and r["stop"] is True
    if arm in ("matched", "pilot", "scaled"):
        old = b.read(BASE / base / f"{key}.json")
        c = b.native_counts(old["response"], True)
        assert row["ids"] == old["ids"] and pair == (c["proposed"], c["accepted"])
    if arm == "matched":
        assert pair == controls["pilot"]["q4",key]
    return pair

def launch(folder, arm, step, controls, targets):
    guard(65)
    folder.mkdir()
    port = b.port_number()
    args = argv(arm, port)
    save(folder / "argv.json", args)
    with b.launch_server(args, b.LIB, folder / "server.log", port, startup_timeout=45):
        for i,key in enumerate(b.KEYS, 1):
            ids = b.read(b.PILOT / "0" / f"{key}.json")["ids"]
            payload = b.completion_payload(ids, 32 if key=="warm" else 160, 8101)
            start = time.perf_counter()
            response = b.request(port, "completion", payload, timeout=40)
            row = dict(wall=time.perf_counter()-start, ids=ids, response=response)
            save(folder / f"{key}.json", row)
            pair = verify(row, key, arm, controls, targets)
            print(f"step={step+i}", folder.name, key, pair, round(row["wall"], 5), flush=True)
            if key in ("warm", "long"):
                (folder / f"{key}-gpu.txt").write_text(b.memory())

def audit(folder, arm, controls, targets):
    args = b.read(folder / "argv.json")
    assert args == argv(arm, int(args[args.index("--port")+1]))
    log = (folder / "server.log").read_text()
    assert f"loading model '{args[args.index('-m')+1]}'" in log
    if arm != "target":
        assert f"loading draft model '{args[args.index('-md')+1]}'" in log
    else:
        assert "loading draft model" not in log
    timings = re.findall(r"(prompt )?eval time =\s*([\d.]+) ms /\s*(\d+) tokens", log)
    assert len(timings) == 2*len(b.KEYS)
    rows, pairs = {}, []
    for i,key in enumerate(b.KEYS):
        row = b.read(folder / f"{key}.json")
        pair = verify(row, key, arm, controls, targets)
        pairs.append(pair)
        t = row["response"]["timings"]
        for j, field in enumerate(("prompt", "predicted")):
            prefix, ms, n = timings[2*i+j]
            assert bool(prefix) == (j == 0) and t[field+"_n"] == int(n)
            assert 0 < t[field+"_ms"] and abs(t[field+"_ms"] - float(ms)) < 0.006
        rows[key] = dict(proposed=pair[0], accepted=pair[1], wall=row["wall"],
                         prefill=t["prompt_ms"]/1000, decode=t["predicted_ms"]/1000,
                         prompt=t["prompt_n"], output=t["predicted_n"])
    witness = b.verify_server(folder, ARMS[arm][0], pairs)
    pid = b.read(folder / "server-owner.json")["pid"]
    mem = []
    for key in ("warm", "long"):
        matches = [int(m) for p,m in re.findall(r"(\d+),\s*(\d+)", (folder / f"{key}-gpu.txt").read_text()) if int(p)==pid]
        assert len(matches)==1 and matches[0]>0
        mem.extend(matches)
    total = {k:sum(r[k] for name,r in rows.items() if name!="warm") for k in rows["warm"]}
    assert total["output"]==800 and total["prompt"]==2572
    print(folder.name, total, "HTTP", round(800/total["wall"],3), mem, flush=True)
    return dict(arm=arm, rows=rows, total=total, memory_mib=mem, **witness)

def run(out, mode):
    controls, targets, results = {}, {}, {}
    if mode == "run":
        guard(340)
        out.mkdir()
    if mode == "test":
        for arm in ("target","pilot","scaled"):
            audit(BASE / ARMS[arm][0], arm, controls, targets)
        return
    for i,arm in enumerate([*ARMS, *reversed(ARMS)]):
        folder = out / f"{i+1:02}-{arm}"
        if mode == "run":
            launch(folder, arm, i*len(b.KEYS), controls, targets)
        results[folder.name] = audit(folder, arm, controls, targets)
        if i == 5:
            print("FORWARD_PASS", flush=True)
    if mode == "run":
        save(out / "results.json", results)
    else:
        assert b.read(out / "results.json") == results
    print("RAW_HEAD_PASS 72 responses")

if __name__ == "__main__":
    mode, name = sys.argv[1:]
    assert mode in ("test","run","audit") and re.fullmatch("rawlive[a-z0-9]+",name)
    run(D / name, mode)
