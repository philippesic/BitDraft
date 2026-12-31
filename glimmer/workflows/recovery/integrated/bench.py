import json
import re
import subprocess
import sys
import time
from pathlib import Path

from graph import HERE, LIB, check_trace

from bitdraft.runtime.server import (
    completion_payload,
    launch_server,
    native_counts,
    port_number,
    request,
    verify_generation,
)

PILOT = HERE.parents[1] / "glimmer-pilot/dc_b1_sk8"
REFERENCE = HERE.parent / "hunts/verify/vh2/1-3-4"
KEYS = ("warm", "code", "prose", "math", "code2", "long")
ARMS = {
    "target": ("target", 4, 0, 0),
    "q4": ("q4", 4, 0, 0),
    "scalar": ("q4", 1, 0, 0),
    "q4-opt": ("q4", 4, 1, 0),
    "target-opt": ("target", 4, 1, 0),
    "w1": ("w1", 4, 0, 2),
    "w1-opt": ("w1", 4, 1, 2),
    "w1-opt-repeat": ("w1", 4, 1, 2),
    "w1-repeat": ("w1", 4, 0, 2),
    "w1-narrow": ("w1", 4, 1, 0),
}


def read(path):
    return json.loads(path.read_text())


def argv(name, port):
    model, tile, fusion, wide = ARMS[name]
    args = read(PILOT / ("0" if model == "target" else "7") / "argv.json")
    args[args.index("--port") + 1] = str(port)
    if model != "target":
        args[args.index("--spec-draft-n-max") + 1] = "3"
    if model == "w1":
        args[args.index("-md") + 1] = str(HERE.parent / "compact/w1a8-Q4_K.gguf")
    args[3:4] = [
        f"GGML_CUDA_DC_TILE={tile}",
        f"BITDRAFT_PACK_W1WIDE={wide}",
        "BITDRAFT_PACK_TRACE=1",
        *(["GGML_CUDA_DC_W1AX_FUSION=1"] if fusion else []),
        str(LIB / "llama-server"),
    ]
    return args


def verify_result(row, key, model, control):
    expected = read(PILOT / "0" / f"{key}.json")
    ids = expected["ids"]
    assert row["ids"] == ids and row["wall"] > 0
    r = row["response"]
    cap = 32 if key == "warm" else 160
    verify_generation(r, completion_payload(ids, cap, 8101), model != "target")
    assert not r["truncated"] and r["timings"]["cache_n"] == 0
    assert len(ids) == r["tokens_evaluated"] == r["timings"]["prompt_n"]
    assert cap == r["tokens_predicted"] == len(r["tokens"]) == r["timings"]["predicted_n"]
    for field in ("tokens", "content", "stop_type", "stopping_word", "stop"):
        assert expected["response"][field] == r[field], (key, field)
    count = native_counts(r, model != "target")
    if model == "q4":
        ref = read(REFERENCE / f"{key}.json")
        assert ids == ref["ids"] and count == native_counts(ref["response"], True)
    if model != "target":
        assert count["proposed"] > 0
    pair = count["proposed"], count["accepted"]
    assert control.setdefault((model, key), pair) == pair, (key, model, pair)
    return pair


def verify_server(folder, name, pairs):
    model, tile, fusion, wide = ARMS[name]
    assert read(folder / "release.json") == {"reaped": True, "returncode": 0}
    maps = (folder / "library-maps.txt").read_text()
    libs = {
        Path(line.split()[-1])
        for line in maps.splitlines()
        if re.search(r"/lib(ggml|llama).*\.so", line)
    }
    assert all(lib.parent == LIB for lib in libs)
    assert {p.name.split(".so")[0] for p in libs} >= {"libllama", "libggml-cuda", "libggml-base"}
    log = (folder / "server.log").read_text()
    assert f"bitdraft_dc limit=32 split_kv_cap=8 moe=0 fusion=off dc_w1ax={fusion}" in log
    summary = next(s for s in log.splitlines() if s.startswith("bitdraft_dc_summary"))
    assert re.search(r"fusion_off=[1-9]", summary)
    for op in ("mmvq", "fattn_vec", "fattn_split"):
        assert re.search(rf"{op}=\d+\(w>1:[1-9]", summary), op
    tiles = re.findall(r"dc_tile width=(\d+) tile=(\d+) type=(\w+)", log)
    if tile == 1:
        assert tiles and all(t == "1" for _, t, _ in tiles)
    else:
        assert ("4", "4", "iq2_xxs") in tiles, tiles
    logged = [(int(p), int(a)) for a, p in re.findall(r"(\d+) accepted /\s*(\d+) generated", log)]
    if model == "target":
        assert not logged and "adding speculative implementation 'draft-dflash2'" not in log
    else:
        assert "adding speculative implementation 'draft-dflash2'" in log and "n_max=3," in log
        assert logged == pairs, (logged, pairs)
    stats = None
    if model == "w1":
        stats = check_trace(log, fusion, wide)
        assert stats["pack_tiled"] > 0 and stats["max_n"] == 4
        assert not any(value for key, value in stats.items() if "_wide" in key)
        if fusion:
            assert stats["swiglu_narrow"] > 0
    else:
        assert "BITDRAFT_PACK_W1 summary" not in log and "W1_M fused" not in log
    return dict(dc=summary, tiles=[list(t) for t in tiles], w1=stats)


def memory():
    return subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        text=True,
    )


def run(out, names, replay):
    control = {}
    step = 0
    results = {}
    for name in names:
        model = ARMS[name][0]
        folder = out / name
        pairs = []
        if not replay:
            folder.mkdir(parents=True)
            port = port_number()
            args = argv(name, port)
            (folder / "argv.json").write_text(json.dumps(args))
            with launch_server(args, LIB, folder / "server.log", port, startup_timeout=60):
                for key in KEYS:
                    ids = read(PILOT / "0" / f"{key}.json")["ids"]
                    payload = completion_payload(ids, 32 if key == "warm" else 160, 8101)
                    start = time.perf_counter()
                    response = request(port, "completion", payload, timeout=40)
                    row = dict(wall=time.perf_counter() - start, ids=ids, response=response)
                    (folder / f"{key}.json").write_text(json.dumps(row))
                    pair = verify_result(row, key, model, control)
                    step += 1
                    print(f"step={step}", name, key, pair, round(row["wall"], 4), flush=True)
                    if key in ("warm", "long"):
                        (folder / f"{key}-gpu.txt").write_text(memory())
        args = read(folder / "argv.json")
        assert argv(name, int(args[args.index("--port") + 1])) == args
        wall = 0
        tokens = 0
        for key in KEYS:
            row = read(folder / f"{key}.json")
            pairs.append(verify_result(row, key, model, control))
            if key != "warm":
                wall += row["wall"]
                tokens += len(row["response"]["tokens"])
        witness = verify_server(folder, name, pairs)
        proposed, accepted = map(sum, zip(*pairs[1:], strict=True))
        pid = read(folder / "server-owner.json")["pid"]
        memory_mib = [
            int(m)
            for key in ("warm", "long")
            for p, m in re.findall(r"(\d+),\s*(\d+)", (folder / f"{key}-gpu.txt").read_text())
            if int(p) == pid
        ]
        record = dict(
            tokens=tokens,
            wall=wall,
            tps=tokens / wall,
            proposed=proposed,
            accepted=accepted,
            server_mib=memory_mib,
        )
        print(name, record, flush=True)
        results[name] = dict(**record, **witness)
    if not replay:
        (out / "results.json").write_text(json.dumps(results, indent=2))
    elif (out / "results.json").is_file():
        assert read(out / "results.json") == results
    else:
        assert list(names) != list(ARMS)
        print("Partial launch audit, no final receipt")
    print("HTTP_PASS", len(names) * len(KEYS))


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[3:] or list(ARMS), sys.argv[2] == "audit")
