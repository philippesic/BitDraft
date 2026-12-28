import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import Any

from bitdraft.clock import now
from bitdraft.config import fixed_slot_environment
from bitdraft.eval.metrics import json_sha256, reconcile, signature, verify_completion
from bitdraft.eval.verifier import mapped_files, validate_sampler_result
from bitdraft.io import (
    integer,
    number,
    read_json,
    record,
    sequence,
    sha256_file,
    string,
    write_json,
)
from bitdraft.runtime.server import (
    completion_payload,
    cuda_identity,
    launch_server,
    port_number,
    request,
    server_argv,
)

Row = dict[str, Any]
INPUTS = Path(__file__).with_name("suite13-inputs.json")
INPUT_HASH = "b7f5b3b19eadae574fb6996f76f3977d8ed978b523f1fcc196ae93146bc34e46"
FIXED = "stock-concurrency-1227/fixed/"
BINS = FIXED + "bin/"
ENV = {"BITDRAFT_PREFILL": "1", "BITDRAFT_VECTOR": "1", "BITDRAFT_BATCH_TRACE": "0"}
MODELS = dict(
    target="models/qwen35-4b-mtp-nvfp4.gguf",
    stock="models/dflash-4b-q4km.gguf",
    w1m="release/hf-staging/Qwen3.5-4B-BitDraft-W1_M.gguf",
    wsp="wsp-clean/W1_M-WSP.gguf",
)
WITNESSES = ("none", "dflash", "w1m", "wsp")
DEFAULT_WITNESS: dict[str, str] = {
    "target": "none",
    "stock": "dflash",
    "w1m": "w1m",
    "wsp": "wsp",
}
TOKENIZER = "runtime-fix-1227/helpers/bin/binary-tokenize"
VERIFIER = "runtime-fix-1227/helpers/bin/binary-verifier-test"
SEED = 1301227


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def gguf_witness(path: Path, witness: str) -> Row:
    from bitdraft.model.weights import gguf_api

    require(witness in WITNESSES, f"unknown draft witness: {witness}")
    require(path.is_file(), f"missing model file: {path}")
    with path.open("rb") as handle:
        require(handle.read(4) == b"GGUF", f"model is not a GGUF file: {path}")
    try:
        reader = gguf_api().GGUFReader(str(path))
        fields = reader.fields
    except Exception as exc:
        raise ValueError(f"unreadable GGUF model: {path}") from exc
    arch = (
        string(fields["general.architecture"].contents())
        if "general.architecture" in fields
        else ""
    )
    w1ax = (
        integer(fields["dflash.w1ax.version"].contents())
        if "dflash.w1ax.version" in fields
        else None
    )
    wsp = (
        integer(fields["dflash.wsp.version"].contents()) if "dflash.wsp.version" in fields else None
    )
    shortlist_size = (
        integer(fields["dflash.vocab_shortlist.size"].contents())
        if "dflash.vocab_shortlist.size" in fields
        else None
    )
    if witness == "none":
        require(
            arch == "qwen35" and w1ax is None and wsp is None,
            "target GGUF cannot carry drafter or WSP markers",
        )
    elif witness == "dflash":
        require(
            arch == "dflash" and w1ax is None and wsp is None,
            "standard DFlash GGUF cannot carry W1_M or WSP markers",
        )
    elif witness == "w1m":
        require(
            arch == "dflash" and w1ax is not None and w1ax >= 1 and wsp is None,
            "W1_M GGUF requires dflash.w1ax.version without WSP marker",
        )
    else:
        require(
            arch == "dflash" and w1ax is not None and w1ax >= 1 and wsp == 1,
            "WSP GGUF requires dflash.w1ax.version and dflash.wsp.version == 1",
        )
    ffn_weights = {
        t.name: t.tensor_type.name
        for t in reader.tensors
        if t.name.endswith((".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight"))
    }
    if witness in ("w1m", "wsp"):
        require(
            not ffn_weights,
            "W1_M/WSP GGUF cannot carry unpacked standard .ffn_*.weight tensors",
        )
    return dict(
        architecture=arch,
        ffn_weights=ffn_weights,
        w1ax_version=w1ax,
        wsp_version=wsp,
        shortlist_size=shortlist_size,
    )


def pins() -> dict[str, str]:
    require(sha256_file(INPUTS) == INPUT_HASH, "suite input definition changed")
    return {k: string(v) for k, v in record(read_json(INPUTS)["files"]).items()}


def verify_files(root: Path, names: list[str]) -> None:
    expected = pins()
    for name in names:
        require(sha256_file(root / name) == expected[name], f"suite pin failed: {name}")


def libraries(root: Path) -> list[Path]:
    return [(root / k).resolve() for k in pins() if k.startswith(BINS + "lib")]


def qualification(root: Path, folder: Path) -> str:
    p = pins()
    result = read_json(folder / "result.json")
    validate_sampler_result(result, "cuda", 10000)
    libs = {
        lib for lib in libraries(root) if not lib.name.startswith(("libmtmd", "libllama-server"))
    }
    require(
        result["target_sha256"] == p[MODELS["target"]]
        and result["runtime_source_sha256"] == p[FIXED + "source.patch"]
        and result["verifier_sha256"] == p[VERIFIER]
        and result["library_sha256"] == {lib.name: sha256_file(lib) for lib in libs}
        and libs <= mapped_files((folder / "library-maps.txt").read_bytes()),
        "unbound CUDA result",
    )
    raw = read_json(folder / "stdout.json")
    require(
        {
            "status",
            "distribution_cases",
            "eos_stopped",
            "match_eos_returned_tokens",
            "eos_returned_tokens",
            "device",
        }
        <= raw.keys()
        and all(result[k] == v for k, v in raw.items()),
        "sampler stdout differs",
    )
    return sha256_file(folder / "result.json")


def query(task: Row, slot: int) -> Row:
    sampled = task["scenario"] == "sampled"
    return completion_payload(
        task["tokens"], task["cap"], task["seed"], 0.7 if sampled else 0.0, 0.9 if sampled else 1.0
    ) | dict(id_slot=slot)


def command(
    root: Path,
    arm: str,
    models: dict[str, str],
    port: int,
    width: int,
    shortlist: str | None = None,
) -> list[str]:
    draft = root / models[arm] if arm != "target" else None
    require(arm != "target" or (draft is None and shortlist is None), "target cannot speculate")
    target = root / models.get("target", MODELS["target"])
    argv = server_argv(
        root / BINS / "llama-server",
        target,
        port,
        32768,
        draft,
        slots=width,
        shortlist=root / shortlist if shortlist is not None else None,
    )
    if width > 1:
        argv += ["--cont-batching", "--no-kv-unified"]
    if draft:
        argv += ["--spec-draft-shortlist-request-rows", "2048"]
    return argv


def waves(tasks: list[Row], width: int) -> list[list[Row]]:
    require(width in (1, 2, 4, 8) and bool(tasks) and len(tasks) % width == 0, "incomplete waves")
    return [[tasks[0] | dict(cap=24)]] + [tasks[i : i + width] for i in range(0, len(tasks), width)]


def execute(
    root: Path,
    folder: Path,
    arm: str,
    models: dict[str, str],
    tasks: list[Row],
    width: int,
    binding: str | None = None,
    *,
    shortlist: str | None = None,
    witness: str | None = None,
) -> None:
    require(fixed_slot_environment() == ENV, "expected fixed slot environment")
    if arm == "target":
        require(shortlist is None and witness in (None, "none"), "target cannot speculate")
    elif witness is not None:
        require(witness in WITNESSES and witness != "none", "drafter needs non-none witness")
    folder.mkdir(parents=True, exist_ok=False)
    port = port_number()
    argv = command(root, arm, models, port, width, shortlist)
    write_json(
        folder / "launch.json",
        dict(
            arm=arm,
            port=port,
            argv=argv,
            env=ENV,
            gpu=cuda_identity(),
            consistent=32,
            inputs=INPUT_HASH,
            plan=json_sha256(tasks),
            **({"binding": binding} if binding is not None else {}),
        ),
    )
    with (
        launch_server(argv, root / BINS, folder / "server.log", port),
        ThreadPoolExecutor(max_workers=width) as pool,
    ):
        for index, block in enumerate(waves(tasks, width)):
            barrier = Barrier(len(block))

            def one(item: tuple[int, Row], sync: Barrier = barrier) -> Row:
                slot, task = item
                payload = query(task, slot)
                require(
                    len(payload["prompt"]) + task["cap"] + 8 < 32768 // width,
                    "insufficient slot context",
                )
                sync.wait(timeout=20)
                start = now()
                response = request(port, "completion", payload, timeout=150)
                end = now()
                return dict(id=task["id"], query=payload, response=response, start=start, end=end)

            receipts = list(pool.map(one, enumerate(block)))
            write_json(folder / f"{index}.json", dict(rows=receipts), indent=None)
            for row in receipts:
                verify_completion(row["response"], row["query"], arm != "target", "draft-dflash")
            print(
                folder.name,
                "wave",
                index,
                "tokens",
                sum(len(r["response"]["tokens"]) for r in receipts),
                flush=True,
            )
    write_json(
        folder / "seal.json", {p.name: sha256_file(p) for p in folder.iterdir() if p.is_file()}
    )


def validate_session(
    root: Path,
    folder: Path,
    arm: str,
    models: dict[str, str],
    tasks: list[Row],
    width: int,
    binding: str | None = None,
    *,
    shortlist: str | None = None,
    witness: str | None = None,
) -> list[Row]:
    if arm == "target":
        require(shortlist is None and witness in (None, "none"), "target cannot speculate")
    seal = read_json(folder / "seal.json")
    require(
        seal
        == {
            p.name: sha256_file(p)
            for p in folder.iterdir()
            if p.is_file() and p.name != "seal.json"
        },
        "session seal mismatch",
    )
    launch = read_json(folder / "launch.json")
    require(
        launch
        == dict(
            arm=arm,
            port=launch["port"],
            argv=command(root, arm, models, integer(launch["port"]), width, shortlist),
            env=ENV,
            gpu=string(launch["gpu"]),
            consistent=32,
            inputs=INPUT_HASH,
            plan=json_sha256(tasks),
            **({"binding": binding} if binding is not None else {}),
        ),
        "launch mismatch",
    )
    require(
        read_json(folder / "release.json") == dict(reaped=True, returncode=0)
        and set(libraries(root)) <= mapped_files((folder / "library-maps.txt").read_bytes()),
        "process or library failure",
    )
    log = (folder / "server.log").read_text(errors="replace")
    draft = arm != "target"
    require(
        f"n_slots = {width}, n_ctx_slot = {32768 // width}, kv_unified = 'false'" in log
        and ("DFlash exec_cropped active" in log) == draft,
        "slot or draft mismatch",
    )
    expected_witness = witness if witness is not None else DEFAULT_WITNESS.get(arm)
    if arm == "target":
        require(expected_witness == "none", "target cannot speculate")
    if expected_witness is not None:
        require(expected_witness in WITNESSES, "unknown draft witness")
        require((expected_witness != "none") == draft, "target cannot speculate")
        require(
            ("WSP CUDA packed projections launched" in log) == (expected_witness == "wsp")
            and ("W1_M fused gate+up+swiglu+down_pack launched" in log)
            == (expected_witness in ("w1m", "wsp")),
            "wrong kernel",
        )
    result: list[Row] = []
    responses: list[Row] = []
    wave_blocks = waves(tasks, width)
    extra_waves = {
        p.name for p in folder.iterdir() if p.is_file() and re.fullmatch(r"\d+\.json", p.name)
    } - {f"{i}.json" for i in range(len(wave_blocks))}
    require(not extra_waves, "unexpected wave receipt file in session")
    last = 0.0
    for index, block in enumerate(wave_blocks):
        rows = [record(v) for v in sequence(read_json(folder / f"{index}.json")["rows"])]
        starts = [number(r["start"]) for r in rows]
        ends = [number(r["end"]) for r in rows]
        require(last <= min(starts) and max(starts) < min(ends), "nonoverlapping or unordered wave")
        last = max(ends)
        for slot, (task, r) in enumerate(zip(block, rows, strict=True)):
            payload = query(task, slot)
            response = record(r["response"])
            require(
                r["id"] == task["id"]
                and json_sha256(r["query"]) == json_sha256(payload)
                and integer(response["id_slot"]) == slot,
                "request drift",
            )
            native = verify_completion(response, payload, draft, "draft-dflash")
            timings = record(response["timings"])
            require(
                (ends[slot] - starts[slot]) * 1000 + 1
                >= number(timings["prompt_ms"]) + number(timings["predicted_ms"]),
                "HTTP shorter than native processing",
            )
            responses.append(response)
            if index:
                result.append(
                    dict(
                        id=task["id"],
                        arm=arm,
                        signature=json_sha256(signature(response)),
                        n=len(sequence(response["tokens"])),
                        hit=response["stop_type"] == "limit",
                        seconds=ends[slot] - starts[slot],
                        wall=max(ends) - min(starts),
                        wave=index,
                        **native,
                    )
                )
    if draft and width == 1:
        rounds = reconcile(log, responses, 1)
        for row, count in zip(result, rounds, strict=True):
            row["rounds"] = count
    else:
        counts = re.findall(r"#gen tokens =\s*(\d+), #acc tokens =\s*(\d+)", log)
        if draft:
            prev_gen = prev_acc = 0
            for gen_s, acc_s in counts:
                gen_v, acc_v = int(gen_s), int(acc_s)
                require(
                    gen_v >= prev_gen and acc_v >= prev_acc and acc_v <= gen_v,
                    "non-monotonic intra-wave counters",
                )
                prev_gen, prev_acc = gen_v, acc_v
        proposed = accepted = 0
        for position, response in enumerate(responses, 1):
            timing = record(response["timings"])
            proposed += integer(timing.get("draft_n", 0))
            accepted += integer(timing.get("draft_n_accepted", 0))
            if draft and (position - 1) % width == 0:
                require(
                    len(counts) >= position
                    and tuple(map(int, counts[position - 1])) == (proposed, accepted),
                    "wave counters disagree",
                )
        require(
            (len(counts) == len(responses) and any(r["proposed"] for r in result))
            if draft
            else not counts,
            "wave counters disagree",
        )
    return result
