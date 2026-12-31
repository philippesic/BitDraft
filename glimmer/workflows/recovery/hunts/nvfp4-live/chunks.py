import re
from pathlib import Path
import sys
import threading
import time

from run import completion_payload, launch_server, port_number, request, stats
from run import (
    budget,
    check,
    command as original,
    headroom,
    here,
    keys,
    load,
    memory,
    observe,
    pilot,
    save,
)


def prefill(lib, port, depth, exact, trace, mode):
    size = 192 if "w" in mode else 64
    args = original(lib, port, depth, exact, trace)
    args[args.index("-b") + 1] = str(size)
    args[args.index("-ub") + 1] = str(size)
    if "c" in mode:
        args.extend(["--ctx-checkpoints", "0"])
    if depth:
        args.extend(["--spec-draft-n-ubatch", "64"])
    return args


def run_mode(mode, arms):
    out = here / sys.argv[1] / mode
    out.mkdir(parents=True)
    free = memory()
    global step
    lib = here / "build/bin"
    ref = None
    for arm in arms:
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
        args = prefill(lib, port, depth, exact, trace, mode)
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
    run_mode("c", ["0t"])
    run_mode("w", ["0t"])
    run_mode("wc", ["0t", "3t", "5et"])
    print("LIVE_FINISHED", flush=True)
