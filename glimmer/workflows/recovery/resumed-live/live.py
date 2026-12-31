import re
from pathlib import Path
import sys
import threading
import time

import ast
import subprocess

root = Path(__file__).resolve().parent
source = root.parent / "hunts/nvfp4-live"
sys.path.insert(0, str(source))
import run
from chunks import prefill
from run import completion_payload, launch_server, port_number, request, stats
from run import (
    check,
    headroom,
    here,
    keys,
    load,
    memory,
    observe,
    pilot,
    save,
)


base = run.draft
updated = root.parent / "frozen-roundtrip/v1/synthetic-step2.gguf"
models = {"0t": None, "3t": base, "3tu": updated}


def budget():
    remaining = subprocess.check_output(["timeout", "8", "python3", root.parent / "astra_remaining.py"], text=True)
    print(remaining.strip(), time.ctime(), flush=True)
    assert ast.literal_eval(remaining)["primary"] >= 10 and time.time() + 130 < run.deadline


def debug(*args):
    argv = prefill(*args)
    argv[argv.index("-lv") + 1] = "5"
    return argv


def run_mode(mode, arms):
    out = root / sys.argv[1]
    out.mkdir(parents=True)
    free = memory()
    global step
    lib = here / "build/bin"
    ref = None
    for arm in arms:
        run.draft = models[arm]
        depth = int(arm[0])
        exact = "e" in arm
        trace = "t" in arm
        folder = out / arm
        folder.mkdir()
        budget()
        idle = free()
        print(arm, "idle", idle, flush=True)
        assert idle >= 15565
        if depth:
            assert ref is not None
            target_peak = headroom(ref)
            assert target_peak >= 960, target_peak
        port = port_number()
        args = debug(lib, port, depth, exact, trace, mode)
        save(folder / "argv.json", args)
        stop = threading.Event()
        watcher = threading.Thread(target=observe, args=(folder, free, stop))
        watcher.start()
        try:
            with launch_server(args, lib, folder / "server.log", port, startup_timeout=45):
                maps = (folder / "library-maps.txt").read_text()
                libs = {
                    Path(l.split()[-1])
                    for l in maps.splitlines()
                    if re.search("/lib(ggml|llama).*so", l)
                }
                assert libs and all(p.parent == lib for p in libs), libs
                stats(folder, "init", port)
                for key in keys:
                    ids = load(pilot / (key + ".json"))["ids"]
                    payload = completion_payload(ids, 32 if key == "warm" else 160, 8101)
                    start = time.perf_counter()
                    response = request(port, "completion", payload, timeout=35)
                    row = dict(wall=time.perf_counter() - start, ids=ids, response=response)
                    save(folder / (key + ".json"), row)
                    stats(folder, key, port)
                    c = check(row, key, depth, ref)
                    step += 1
                    print(f"step={step}", arm, key, c, round(row["wall"], 4), free(), flush=True)
        finally:
            stop.set()
            watcher.join()
        assert load(folder / "release.json") == dict(reaped=True, returncode=0)
        print(arm, "min_free", headroom(folder), flush=True)
        if ref is None:
            assert not depth
            ref = folder
    print("MODE_FINISHED", mode, flush=True)


if __name__ == "__main__":
    step = 0
    run_mode("wc", models)
    print("LIVE_FINISHED", flush=True)
