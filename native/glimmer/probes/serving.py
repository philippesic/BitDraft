import argparse
import importlib
import random
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

R = Path("artifacts/recovery").resolve()
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "glimmer/workflows/recovery/nvfp4-down"))
p = importlib.import_module("panel")

live = p.live
live.pilot = R.parent / "glimmer-pilot/dc_b1_sk8/0"
live.target = R / "local-nvfp4/models/Muse-Glimmer-1.5-30B-NVFP4.gguf"
CPU_OVERRIDES = {
    "gpu_fc": r"^fc\.weight=CPU",
    "gpu_down": r"^blk\.4\.ffn_down\.weight=CPU",
    "gpu_attn": r"^blk\.[0-2]\.attn_(q|k|v|output)\.weight=CPU",
}
GPU_GROUPS = {
    "custom": (),
    **{name: (name,) for name in CPU_OVERRIDES},
    "gpu_fc_attn": ("gpu_fc", "gpu_attn"),
    "gpu_body": tuple(CPU_OVERRIDES),
}
EXPORT_ARMS = tuple(GPU_GROUPS)
MATCHED_LAYERS = {"matched": 2, "matched3": 3}


def compare(folder: Path, keys: Iterable[str] = ("warm", "code", "lookup")) -> None:
    target = folder.with_name("target-" + folder.name.split("-", 1)[1])
    for key in keys:
        ref = live.load(target / (key + ".json"))
        row = live.load(folder / (key + ".json"))
        if row["ids"] != ref["ids"]:
            raise ValueError(f"{folder}/{key} prompt differs")
        for field in ("tokens", "content", "stop", "stop_type", "stopping_word"):
            if row["response"][field] != ref["response"][field]:
                raise ValueError(f"{folder}/{key} {field} differ from target")


def prompts(
    port: int, size: int, answer: int
) -> tuple[dict[str, tuple[list[int], int]], list[str]]:
    def encode(s: str) -> list[int]:
        tokens = live.request(port, "tokenize", {"content": s, "add_special": False})["tokens"]
        return list(tokens)

    warm = live.load(live.pilot / "warm.json")["ids"]
    code = live.load(live.pilot / "code.json")["ids"]
    start = code[: code.index(200008) + 4]
    rng = random.Random(811)
    data = encode(
        "".join(
            f"Record {i}: station {rng.randrange(100, 999)}, reading {rng.randrange(10000, 99999)} units.\n"
            for i in range(3000)
        )
    )
    labels = ["SABLE", "HAZEL", "RAVEN"]
    values = ["719483", "256907", "843162"]
    records = [
        encode(f"\nDispatch receipt for {k} is {v}.\n") for k, v in zip(labels, values, strict=True)
    ]
    question = (
        "\nGive the dispatch receipt numbers for SABLE, HAZEL, RAVEN, in that order, "
        "one per line. Then write Python code to parse these receipts. Include tests."
    )
    if answer == 512:
        question += " Include a command-line interface and a full unittest suite with at least ten test cases."
    end = encode(question) + code[-3:] + encode(" to=user") + [200023]
    body = data[: size - answer - 128 - len(start) - len(end) - sum(map(len, records))]
    for frac, record in reversed(list(zip([0.09, 0.47, 0.88], records, strict=True))):
        i = int(frac * len(body))
        body[i:i] = record
    ids = start + body + end
    assert len(ids) == size - answer - 128
    return {"warm": (warm, 24), "code": (code, 128), "lookup": (ids, answer)}, values


def command(
    spec: str,
    libraries: Path,
    loader: Path | None,
    port: int,
    export: Path | None = None,
    split_kv: int = 8,
) -> list[str]:
    arm, length, cache, placement = spec.split("-")
    if (
        (arm not in ("target", "down", *MATCHED_LAYERS) and not (arm in EXPORT_ARMS and export))
        or cache not in ("q4_0", "q8_0", "f16")
        or length not in ("8", "16", "32")
        or placement not in ("cpu", "gpu")
        or split_kv not in (1, 8)
    ):
        raise ValueError(spec)
    ctx = int(length) * 1024
    draft = arm != "target"
    args = live.command(libraries, port, 3 if draft else 0, False, False)
    args.remove("BITDRAFT_PACK_TRACE=1")
    args[args.index("GGML_CUDA_DECODE_CONSISTENT_SPLIT_KV=8")] = (
        f"GGML_CUDA_DECODE_CONSISTENT_SPLIT_KV={split_kv}"
    )
    args[1:1] = [
        "OMP_NUM_THREADS=1",
        f"LD_LIBRARY_PATH={loader}:{libraries}" if loader else f"LD_LIBRARY_PATH={libraries}",
    ]
    args += "-tb 8 -td 8 -tbd 8 --threads-http 2".split()
    for k, v in [
        ("-c", str(ctx)),
        ("-t", "8"),
        ("--cache-type-k", cache),
        ("--cache-type-v", cache),
    ]:
        args[args.index(k) + 1] = v
    if arm in MATCHED_LAYERS:
        args[args.index("-md") + 1] = str(R / "raw-head/v1/matched-Q4_K.gguf")
        args[args.index("-ngld") + 1] = str(MATCHED_LAYERS[arm])
    if arm == "down" or arm in EXPORT_ARMS:
        args[args.index("-md") + 1] = str(
            R / "compact-down/w1a8-down-Q4_K.gguf" if arm == "down" else export
        )
        for name, override in CPU_OVERRIDES.items():
            if name not in GPU_GROUPS.get(arm, ()):
                args[args.index("-otd") + 1] += "," + override
    if placement == "cpu":
        args.append("--no-kv-offload")
    return list(args)


@contextmanager
def server(
    folder: Path,
    libraries: Path,
    loader: Path | None,
    export: Path | None = None,
    split_kv: int = 8,
) -> Iterator[tuple[int, Callable[[], float]]]:
    spec = folder.name
    port = live.port_number()
    args = command(spec, libraries, loader, port, export, split_kv)
    folder.mkdir()
    free = live.memory()
    idle = free()
    print(spec, "idle", idle)
    live.save(folder / "idle.json", idle)
    live.save(folder / "argv.json", args)
    stop = threading.Event()
    watch = threading.Thread(target=p.monitor, args=(folder, free, stop))
    watch.start()
    try:
        with live.launch_server(args, libraries, folder / "server.log", port, startup_timeout=45):
            maps = (folder / "library-maps.txt").read_text()
            assert str(libraries / "libggml-cuda.so") in maps
            yield port, free
    finally:
        stop.set()
        watch.join()
    assert live.load(folder / "release.json") == dict(reaped=True, returncode=0)


def run(
    out: Path,
    spec: str,
    libraries: Path,
    loader: Path | None,
    answer: int,
    export: Path | None = None,
    split_kv: int = 8,
) -> None:
    folder = out / spec
    draft = not spec.startswith("target-")
    ctx = int(spec.split("-")[1]) * 1024
    with server(folder, libraries, loader, export, split_kv) as (port, free):
        cases, values = prompts(port, ctx, answer)
        for key, (ids, cap) in cases.items():
            payload = live.completion_payload(ids, cap, 8101)
            t = time.perf_counter()
            resp = live.request(port, "completion", payload, timeout=165)
            row = dict(wall=time.perf_counter() - t, ids=ids, response=resp)
            live.save(folder / (key + ".json"), row)
            live.stats(folder, key, port)
            live.verify_generation(resp, payload, draft)
            times = resp["timings"]
            assert times["cache_n"] == 0 and not resp["truncated"] and times["prompt_n"] == len(ids)
            assert len(resp["tokens"]) == times["predicted_n"] > 0
            counts = live.native_counts(resp, draft)
            assert bool(counts["proposed"]) == draft
            found = resp["content"].strip().splitlines()[:3] == values if key == "lookup" else None
            print(
                spec,
                key,
                len(ids),
                len(resp["tokens"]),
                round(row["wall"], 3),
                round(times["prompt_ms"]),
                round(times["predicted_per_second"], 2),
                counts,
                found,
                free(),
            )
    if f"bitdraft_dc limit=32 split_kv_cap={split_kv} " not in (folder / "server.log").read_text():
        raise ValueError("unexpected decode consistency settings")
    if draft:
        compare(folder)
    print("min_free", spec, live.headroom(folder))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bin", type=Path)
    mode.add_argument("--audit", action="store_true")
    parser.add_argument("--loader", type=Path)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--answer", type=int, choices=(128, 512), default=128)
    parser.add_argument("--split-kv", type=int, choices=(1, 8), default=8)
    parser.add_argument("run")
    parser.add_argument("cases", nargs="+")
    opts = parser.parse_args()
    if Path(opts.run).name != opts.run or opts.run in ("", ".", ".."):
        parser.error("choose a new run name")
    root = Path("artifacts/glimmer/serving") / opts.run
    if opts.audit:
        for setting in opts.cases:
            if (
                Path(setting).name != setting
                or setting.partition("-")[0] not in (*MATCHED_LAYERS, "down", *EXPORT_ARMS)
                or "-" not in setting
            ):
                parser.error("audit requires draft cases")
            compare(root / setting)
        print("Exact draft responses:", len(opts.cases) * 3)
        sys.exit(0)
    root.mkdir(parents=True)
    vars(p)["END"] = time.time() + 1040
    for step, setting in enumerate(opts.cases, 1):
        if (
            not setting.startswith("target-")
            and not (root / ("target-" + setting.partition("-")[2])).is_dir()
        ):
            parser.error("run the matching target case before its draft cases")
        run(
            root,
            setting,
            opts.bin.resolve(),
            opts.loader.resolve() if opts.loader else None,
            opts.answer,
            opts.export.resolve(strict=True) if opts.export else None,
            opts.split_kv,
        )
        print(f"step={step}")
    print("PANEL_DONE")
